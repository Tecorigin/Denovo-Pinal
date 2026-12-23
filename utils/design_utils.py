import json
import torch 
import os
from omegaconf import OmegaConf
from transformers import AutoTokenizer, EsmTokenizer
from collections import OrderedDict
from transformers import GenerationConfig
import torch.nn as nn
import logging
from rich.logging import RichHandler
from tqdm import tqdm
from models import StructureTokenPredictionModel, SaProtIFModel
from utils.device_utils import (
    device_count,
    get_device,
    get_device_total_memory_gib,
    get_device_type,
    supports_safetensors_direct_device,
    synchronize,
    torch_load_compat,
)
try:
    from utils.tccl_p2p import copy_tensor as _p2p_copy
except Exception:  # pragma: no cover
    _p2p_copy = None


def _init_pipeline_tccl(plan):
    if plan is None or _p2p_copy is None:
        return False
    try:
        backend = get_device_type(DEVICE)
        if backend != "sdaa":
            return False
        from utils.tccl_p2p import init as init_tccl
        devices = [plan["lm_device"]] + list(plan["gpt_device_map"].keys())
        ok = init_tccl(devices)
        if ok:
            logger.info("TCCL P2P active for devices %s", devices)
        return ok
    except Exception as exc:  # pragma: no cover
        logger.warning("TCCL P2P init failed (%s); falling back to synchronized .to()", exc)
        return False


def _move_tensor(tensor, device):
    if tensor is None or tensor.device == torch.device(device):
        return tensor
    if _p2p_copy is not None:
        return _p2p_copy(tensor, device)
    return tensor.to(device)

T2struct_NAMES=["T2struct-1.2B", "T2struct-15.5B"]
SAPROT_NAMES=["SaProt-T", "SaProt-O"]
MODEL_ROOT = os.environ.get("PINAL_MODEL_ROOT", "weights/Pinal")
DEVICE = get_device()
SAPROT_DEVICE = os.environ.get("SAPROT_DEVICE", "").strip() or DEVICE
T2STRUCT_PIPELINE = os.environ.get("PINAL_T2STRUCT_PIPELINE", "auto").strip().lower()
T2STRUCT = os.environ.get("DEFAULT_MODEL_T2STRUCT", "pytorch_model.bin")
T2struct_NAME = os.environ.get("T2struct_NAME", "T2struct-1.2B")

FORMAT = "%(message)s"
logging.basicConfig(level="INFO", format=FORMAT, datefmt="[%X]", handlers=[RichHandler()])
logger = logging.getLogger("rich")

TO_LIST = lambda seq: [
            seq[i, ...].detach().cpu().numpy().tolist() for i in range(seq.shape[0])
        ]


def _resolve_safetensors_files(model_dir, preferred_filename=None):
    """Return ordered safetensors shard path(s) if available, else None for legacy .bin fallback."""
    if preferred_filename:
        preferred_path = os.path.join(model_dir, preferred_filename)
        if preferred_filename.endswith(".safetensors.index.json") and os.path.isfile(preferred_path):
            with open(preferred_path, "r", encoding="utf-8") as fh:
                weight_map = json.load(fh)["weight_map"]
            return [os.path.join(model_dir, fname) for fname in sorted(set(weight_map.values()))]
        if preferred_filename.endswith(".safetensors") and os.path.isfile(preferred_path):
            return [preferred_path]
        # Respect an explicitly customized non-default .bin checkpoint filename (e.g. pytorch_model-740k.bin)
        if preferred_filename != "pytorch_model.bin" and os.path.isfile(preferred_path):
            return None

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            weight_map = json.load(fh)["weight_map"]
        return [os.path.join(model_dir, fname) for fname in sorted(set(weight_map.values()))]

    single_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(single_path):
        return [single_path]

    return None


def _materialize_meta_buffers(model, device, dtype=torch.bfloat16, device_map_fn=None):
    """Materialize non-persistent buffers left on 'meta' after meta-device initialization."""
    for mod_name, module in model.named_modules():
        for buf_name, buf in list(module._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            full_name = f"{mod_name}.{buf_name}" if mod_name else buf_name
            buf_device = device_map_fn(full_name) if device_map_fn is not None else device
            if buf_name == "bias" and buf.ndim == 4 and buf.dtype == torch.bool:
                max_positions = buf.shape[-1]
                module._buffers[buf_name] = torch.tril(
                    torch.ones((max_positions, max_positions), dtype=torch.bool, device=buf_device)
                ).view(1, 1, max_positions, max_positions)
            elif buf_name == "masked_bias" and buf.ndim == 0:
                module._buffers[buf_name] = torch.tensor(-1e4, dtype=dtype, device=buf_device)
            elif buf_name == "position_ids" and buf.ndim == 2:
                module._buffers[buf_name] = torch.arange(
                    buf.shape[-1], dtype=buf.dtype, device=buf_device
                ).expand((1, -1))
            elif buf_name == "token_type_ids" and buf.ndim == 2:
                module._buffers[buf_name] = torch.zeros(
                    buf.shape, dtype=buf.dtype, device=buf_device
                )
            else:
                raise RuntimeError(
                    f"Unexpected unmaterialized meta buffer: {mod_name}.{buf_name} "
                    f"(shape={tuple(buf.shape)}, dtype={buf.dtype})"
                )


def _should_use_t2struct_pipeline(cfg, model_name):
    """Decide whether to split T2struct across multiple accelerator devices (e.g. 4x 15GiB T100)."""
    mode = os.environ.get("PINAL_T2STRUCT_PIPELINE", T2STRUCT_PIPELINE).strip().lower()
    backend = get_device_type(DEVICE)
    if backend not in ("sdaa", "cuda"):
        return False
    cnt = device_count(backend)
    if cnt < 2:
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    # Auto mode: pipeline large (15.5B / gpt2-huge) models when single-device VRAM < 34 GiB
    is_large = ("15" in str(model_name)) or ("huge" in str(cfg.model.get("plm_type", "")))
    if not is_large:
        return False
    mem_gib = get_device_total_memory_gib(0, backend)
    return mem_gib is not None and mem_gib < 34.0


def _build_t2struct_pipeline_plan(model, backend, num_devices):
    """Assign T5 encoder to device 0 and evenly shard GPT-2 layers across remaining devices."""
    lm_device = f"{backend}:0"
    gpt_dev_ids = list(range(1, min(num_devices, 4)))
    if not gpt_dev_ids:
        gpt_dev_ids = [0]

    num_layers = len(model.plm.transformer.h)
    gpt_device_map = {}
    base = num_layers // len(gpt_dev_ids)
    rem = num_layers % len(gpt_dev_ids)
    stage_counts = None
    stages_env = os.environ.get("PINAL_T2STRUCT_GPT_STAGES", "").strip()
    if stages_env:
        stage_counts = [int(x) for x in stages_env.split(",")]
        if len(stage_counts) != len(gpt_dev_ids) or sum(stage_counts) != num_layers:
            raise ValueError(
                f"PINAL_T2STRUCT_GPT_STAGES={stages_env} must have {len(gpt_dev_ids)} "
                f"entries summing to {num_layers}"
            )
    cursor = 0
    layer_to_device = {}
    for idx, dev_id in enumerate(gpt_dev_ids):
        count = stage_counts[idx] if stage_counts is not None else base + (1 if idx < rem else 0)
        layers = list(range(cursor, cursor + count))
        gpt_device_map[dev_id] = layers
        for layer_idx in layers:
            layer_to_device[layer_idx] = f"{backend}:{dev_id}"
        cursor += count

    first_device = f"{backend}:{gpt_dev_ids[0]}"
    last_device = f"{backend}:{gpt_dev_ids[-1]}"

    def device_map_fn(name):
        if name.startswith("lm."):
            return lm_device
        if name.startswith("plm.transformer.h."):
            parts = name.split(".")
            if len(parts) > 3 and parts[3].isdigit():
                return layer_to_device[int(parts[3])]
        if name.startswith("plm.transformer.ln_f."):
            return last_device
        return first_device

    return {
        "lm_device": lm_device,
        "gpt_device_map": gpt_device_map,
        "first_device": first_device,
        "last_device": last_device,
        "device_map_fn": device_map_fn,
    }


def _load_model_from_safetensors(
    model_cls,
    model_cfg,
    shard_paths,
    device=DEVICE,
    dtype=torch.bfloat16,
    strict=True,
    strip_module_prefix=False,
    pipeline_plan_builder=None,
):
    """Low-RAM loader: instantiate on 'meta', stream safetensors shards straight to target device(s)."""
    from safetensors.torch import load_file

    with torch.device("meta"):
        model = model_cls(model_cfg)

    pipeline_plan = pipeline_plan_builder(model) if pipeline_plan_builder is not None else None
    device_map_fn = pipeline_plan["device_map_fn"] if pipeline_plan is not None else None

    expected_keys = set(model.state_dict().keys())
    loaded_keys = set()
    unexpected_keys = []
    target_device = str(device)
    load_device = (
        "cpu"
        if device_map_fn is not None
        else (target_device if supports_safetensors_direct_device(target_device) else "cpu")
    )

    for shard_path in shard_paths:
        raw_shard = load_file(shard_path, device=load_device)
        shard_sd = OrderedDict()
        pinned_keep = []
        copied_sdaa = False
        copied_cuda = False
        for k, v in raw_shard.items():
            new_k = k[len("module."):] if (strip_module_prefix and k.startswith("module.")) else k
            if new_k not in expected_keys:
                unexpected_keys.append(new_k)
                continue
            dest_device = device_map_fn(new_k) if device_map_fn is not None else target_device
            dest_backend = get_device_type(dest_device)
            needs_cast = v.is_floating_point() and v.dtype != dtype
            needs_move = load_device != dest_device
            if (needs_cast or needs_move) and load_device == "cpu" and dest_backend in ("sdaa", "cuda"):
                if needs_cast:
                    v = v.to(dtype=dtype)
                pinned = v.pin_memory()
                v = pinned.to(device=dest_device, non_blocking=True)
                pinned_keep.append(pinned)
                copied_sdaa = copied_sdaa or dest_backend == "sdaa"
                copied_cuda = copied_cuda or dest_backend == "cuda"
            elif needs_cast:
                v = v.to(device=dest_device, dtype=dtype)
            elif needs_move:
                v = v.to(device=dest_device)
            shard_sd[new_k] = v
            loaded_keys.add(new_k)
        del raw_shard
        if pinned_keep:
            if copied_sdaa:
                torch.sdaa.synchronize()
            if copied_cuda:
                torch.cuda.synchronize()
            del pinned_keep

        if shard_sd:
            model.load_state_dict(shard_sd, strict=False, assign=True)
        del shard_sd

    missing_keys = sorted(expected_keys - loaded_keys)
    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(
            f"Error loading safetensors state_dict for {model_cls.__name__}: "
            f"missing_keys={missing_keys[:10]} (total {len(missing_keys)}), "
            f"unexpected_keys={unexpected_keys[:10]} (total {len(unexpected_keys)})"
        )

    _materialize_meta_buffers(
        model,
        device=device,
        dtype=dtype,
        device_map_fn=device_map_fn,
    )

    if pipeline_plan is not None:
        model.plm.device_map = pipeline_plan["gpt_device_map"]
        model.plm.model_parallel = True
        model.plm.transformer.device_map = pipeline_plan["gpt_device_map"]
        model.plm.transformer.model_parallel = True
        model.plm.transformer.first_device = pipeline_plan["first_device"]
        model.plm.transformer.last_device = pipeline_plan["last_device"]
        logger.info(
            f"Pipeline-parallel T2struct active: T5->{pipeline_plan['lm_device']}, "
            f"GPT2 device_map={pipeline_plan['gpt_device_map']}"
        )
        _init_pipeline_tccl(pipeline_plan)

    remaining_meta = [
        name for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if tensor is not None and tensor.is_meta
    ]
    if remaining_meta:
        raise RuntimeError(
            f"Unmaterialized meta tensors remain in {model_cls.__name__}: {remaining_meta[:10]}"
        )

    return model


def load_T2struct(cfg, model_name):
    model_dir = os.path.join(MODEL_ROOT, model_name)
    shard_paths = _resolve_safetensors_files(model_dir, preferred_filename=T2STRUCT)
    use_pipeline = _should_use_t2struct_pipeline(cfg, model_name)
    backend = get_device_type(DEVICE)
    use_tp = os.environ.get("PINAL_T2STRUCT_TP", "").strip().lower() in ("1", "true", "yes", "on")

    if shard_paths is not None:
        if use_tp:
            from utils.tp_shard import load_t2struct_safetensors_tp

            logger.info(f"Loading {model_name} from safetensors with TP on {backend}...")
            return load_t2struct_safetensors_tp(
                cfg, shard_paths, backend, dtype=torch.bfloat16
            )
        plan_builder = (
            (lambda m: _build_t2struct_pipeline_plan(m, backend, device_count(backend)))
            if use_pipeline
            else None
        )
        logger.info(
            f"Loading {model_name} from safetensors ({len(shard_paths)} file(s)) "
            f"on {'multi-' + backend + ' pipeline' if use_pipeline else DEVICE}..."
        )
        return _load_model_from_safetensors(
            StructureTokenPredictionModel,
            cfg.model,
            shard_paths,
            device=DEVICE,
            dtype=torch.bfloat16,
            strict=True,
            pipeline_plan_builder=plan_builder,
        )

    model = StructureTokenPredictionModel(cfg.model).to(torch.bfloat16) # Since we train the model with bfloat16

    model_path = os.path.join(model_dir, T2STRUCT)
    if not os.path.exists(model_path):
        files = [f for f in os.listdir(model_dir) if f.startswith("pytorch_model_part")]
        if len(files) == 12: # since we split the model into 12 parts
            import shutil
            logger.info(f"{model_name} is split into 12 parts, merging...")
            model_path = os.path.join(model_dir, "pytorch_model.bin")
            with open(model_path, "wb") as dst:
                for filename in sorted(files):
                    with open(os.path.join(model_dir, filename), "rb") as src:
                        shutil.copyfileobj(src, dst)
            logger.info(f"{model_name} merged successfully (source parts retained).")
        else:
            raise FileNotFoundError(f"Model {model_name} not found.")

    model.load_state_dict(torch_load_compat(model_path, map_location='cpu'))

    if use_pipeline:
        plan = _build_t2struct_pipeline_plan(model, backend, device_count(backend))
        model.lm = model.lm.to(plan["lm_device"])
        model.plm.parallelize(plan["gpt_device_map"])
        _init_pipeline_tccl(plan)
        return model
    return model.to(DEVICE)

    
def load_T2struct_tokenizers(cfg):
    text_tokenizer =  AutoTokenizer.from_pretrained(cfg.model["lm"])
    structure_tokenizer = EsmTokenizer.from_pretrained(cfg.model["tokenizer"])
    return text_tokenizer, structure_tokenizer


def load_SaProtT(cfg, SaProt_name="SaProt-T"):
    model_dir = os.path.join(MODEL_ROOT, SaProt_name)
    saprot_dev = os.environ.get("SAPROT_DEVICE", "").strip() or SAPROT_DEVICE
    shard_paths = _resolve_safetensors_files(model_dir)
    if shard_paths is not None:
        logger.info(
            f"Loading {SaProt_name} from safetensors ({len(shard_paths)} file(s)) on {saprot_dev}..."
        )
        return _load_model_from_safetensors(
            SaProtIFModel,
            cfg.model,
            shard_paths,
            device=saprot_dev,
            dtype=torch.bfloat16,
            strict=False,
            strip_module_prefix=True,
        )

    model = SaProtIFModel(cfg.model).to(torch.bfloat16)
    ckpt = torch_load_compat(os.path.join(model_dir, "pytorch_model.bin"), map_location='cpu')
    ckpt_model = OrderedDict({k[len("module."):]: v for k, v in ckpt["state_dict"].items()})
    model.load_state_dict(ckpt_model, strict=False)
    return model.to(saprot_dev)


def load_SaProt_tokenizers(cfg):
    SaProt_tokenizer = EsmTokenizer.from_pretrained("checkpoints/SaProt")
    text_tokenizer = AutoTokenizer.from_pretrained("checkpoints/microsoft-BiomedNLP-PubMedBERT-base-uncased-abstract")
    return SaProt_tokenizer, text_tokenizer
    

def load_T2struct_and_tokenizers(model_name=None):
    name = model_name or T2struct_NAME
    assert name in T2struct_NAMES or os.path.isdir(os.path.join(MODEL_ROOT, name)), f"Unknown T2struct model: {name}"
    logger.info("T2struct Model: " + name)
    cfg = OmegaConf.load(os.path.join(MODEL_ROOT, name, "config.yaml"))
    use_padded_gemm = get_device_type(DEVICE) == "sdaa" and os.environ.get("T2S_GEMM") == "padd"
    if use_padded_gemm:
        import t2s_ext
        t2s_ext.patch_conv1d()

    model = load_T2struct(cfg, name).eval().requires_grad_(False)
    text_tokenizer, structure_tokenizer = load_T2struct_tokenizers(cfg)
    use_fast_self = os.environ.get("T2S_FAST_SELF", "1") == "1"
    if getattr(model.plm, "tp_devices", None):
        use_padded_gemm = False
    if os.environ.get("T2S_PATCHES", "0") == "1" and get_device_type(DEVICE) == "sdaa":
        import t2s_ext
        n_cross = t2s_ext.patch_cross_kv(model)
        kv_max = int(os.environ.get("T2S_KV_MAX_LEN", "0") or 0) or None
        # The repo-local self-attention patch owns the static KV cache when
        # enabled; avoid installing two competing caches on the same layers.
        kv_ok = False if use_fast_self else t2s_ext.patch_kv_cache(model=model, max_len=kv_max)
        logger.info(
            f"t2s_ext extras: cross_kv_layers={n_cross} kv_cache={bool(kv_ok)} "
            f"kv_max={kv_max or 'auto'} fast_self={use_fast_self}"
        )
    if use_padded_gemm:
        devices = list(range(device_count("sdaa")))
        with torch.no_grad(), torch.random.fork_rng(devices=devices, device_type="sdaa"):
            if os.environ.get("PINAL_FAST_PAD_PREP", "1") != "0":
                from utils.fast_prepare import prepare_padding_fast
                prep_stats = prepare_padding_fast(model, offload=True)
                logger.info(
                    f"Padding weights prepared on SDAA in {prep_stats['elapsed_s']:.2f}s "
                    f"for {prep_stats['layers']} layers."
                )
            else:
                t2s_ext.prepare_padding(model, offload=True)
            # Calibrate range fallbacks once, preserving the caller's RNG state.
            inputs = T2structPrepareGenerationInputs(
                model, "Green fluorescent protein.", text_tokenizer, structure_tokenizer
            )
            warmup = T2structDefaultGenerationConfig(1.0, min_length=0)
            warmup.max_length = 4
            # Graph decode must not capture during calibration: the warm-up
            # detects range fallbacks (and the caller may restore/re-arm them
            # afterwards), while graph capture freezes the audited branch and
            # cannot run the per-call magnitude probe reliably under capture.
            _saved_graph_env = os.environ.get("T2S_GRAPH_DECODE")
            os.environ["T2S_GRAPH_DECODE"] = "0"
            try:
                T2structGeneration(model, inputs, warmup, structure_tokenizer, num_return_sequences=5)
            finally:
                if _saved_graph_env is None:
                    os.environ.pop("T2S_GRAPH_DECODE", None)
                else:
                    os.environ["T2S_GRAPH_DECODE"] = _saved_graph_env
            t2s_ext.restore_padding_fallbacks(model)
            # Re-arm the warm-up range fallbacks on the packed hgemm path with a
            # power-of-two scaled input (exact in bf16) and rescaled effective
            # certificate bound.  Torch addmm on those layers is ~5.6x slower.
            if os.environ.get("PINAL_SCALED_RESTORED", "1") != "0":
                try:
                    from utils.fast_prepare import rearm_range_restored_padding
                    _rearm = rearm_range_restored_padding(
                        model,
                        scale_pow=int(os.environ.get("PINAL_SCALED_RESTORED_POW", "8")),
                    )
                    logger.info(
                        f"scaled padded hgemm re-armed: {_rearm['modules']} module(s), "
                        f"{_rearm['bytes']} bo bytes, {_rearm['elapsed_s']:.2f}s, "
                        f"skipped={_rearm['skipped']}"
                    )
                except Exception as exc:  # pragma: no cover
                    logger.warning(f"scaled padded re-arm skipped: {exc}")
            # Any graph captured before calibration would hold stale weights or
            # fallback branches; drop it so the next request captures fresh.
            try:
                from utils.fast_decode_graph import reset as _reset_graph_decode
                _reset_graph_decode(model)
            except Exception:
                pass
    # Repo-local cross-attention fast path: request-level cross K/V cache,
    # leaner cross-attention forward, and no per-step encoder device transfers.
    if os.environ.get("T2S_FAST_CROSS", "1") == "1":
        try:
            from utils.fast_cross_attn import install as _install_fast_cross
            n_fast = _install_fast_cross(model)
            logger.info(f"fast cross-attn: {n_fast} layer(s)")
        except Exception as exc:  # pragma: no cover
            logger.warning(f"fast cross-attn install skipped: {exc}")
    # Repo-local self-attention static KV cache + lean single-token decode.
    if use_fast_self:
        try:
            from utils.fast_self_attn import install as _install_fast_self
            n_self = _install_fast_self(model)
            logger.info(f"fast self-attn static KV: {n_self} layer(s)")
        except Exception as exc:  # pragma: no cover
            logger.warning(f"fast self-attn install skipped: {exc}")
    return model, text_tokenizer, structure_tokenizer

def load_SaProtT_and_tokenizers(SaProt_name="SaProt-T"):
    assert SaProt_name in SAPROT_NAMES or os.path.isdir(os.path.join(MODEL_ROOT, SaProt_name)), f"Unknown SaProt model: {SaProt_name}"
    cfg = OmegaConf.load(os.path.join(MODEL_ROOT, SaProt_name, "config.yaml"))
    model = load_SaProtT(cfg, SaProt_name)
    model = model.eval()
    SaProt_tokenizer, text_tokenizer = load_SaProt_tokenizers(cfg)
    return model, text_tokenizer, SaProt_tokenizer


def load_SaProtO_and_tokenizers(SaProt_name="SaProt-O"):
    assert SaProt_name in SAPROT_NAMES or os.path.isdir(os.path.join(MODEL_ROOT, SaProt_name)), f"Unknown SaProt model: {SaProt_name}"
    cfg = OmegaConf.load(os.path.join(MODEL_ROOT, SaProt_name, "config.yaml"))
    model = load_SaProtT(cfg, SaProt_name)
    model = model.eval()
    SaProt_tokenizer, text_tokenizer = load_SaProt_tokenizers(cfg)
    return model, text_tokenizer, SaProt_tokenizer


def load_pinal(t2struct_name=None, saprot_name="SaProt-T"):
    logger.info("Loading Pinal...")
    # global t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer
    
    t2struct, text_tokenizer, structure_tokenizer = load_T2struct_and_tokenizers(t2struct_name)
    saprot, saprot_text_tokenizer, saprot_tokenizer = load_SaProtT_and_tokenizers(saprot_name)
    logger.info("Pinal loaded successfully.")
    return t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer

def T2structDefaultGenerationConfig(temperature, min_length=64):
    return GenerationConfig(
        temperature=temperature,
        top_k=40,
        top_p=1,
        do_sample=True,
        num_beams=1,
        repetition_penalty=1.0,
        max_length=1024,
        min_length=min_length,
    )

@torch.no_grad()
def T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer):
    tp_devices = getattr(t2struct.plm, "tp_devices", None)
    lm_device = next(t2struct.lm.parameters()).device
    if getattr(t2struct.plm, "model_parallel", False):
        plm_device = torch.device(t2struct.plm.transformer.first_device)
    else:
        plm_device = next(t2struct.plm.parameters()).device

    # Small LRU cache for the T5 encoder output, keyed by description text.
    # In serving, repeated submissions of the same description skip the T5
    # encoder pass entirely (the decoder cross-KV cache reuses the rest).
    enc_cache = None
    enc_key = (desc, id(text_tokenizer))
    cached_enc = None
    if os.environ.get("T2S_ENC_CACHE", "1") == "1":
        try:
            from collections import OrderedDict
            enc_cache = getattr(t2struct, "_fast_enc_cache", None)
            if enc_cache is None:
                enc_cache = OrderedDict()
                setattr(t2struct, "_fast_enc_cache", enc_cache)
            cached_enc = enc_cache.get(enc_key)
            if cached_enc is not None and (cached_enc[0].device != plm_device or cached_enc[0].shape[0] != 1):
                cached_enc = None
        except Exception:
            enc_cache = None
            cached_enc = None

    if cached_enc is not None:
        text_hidden_states, text_attention_mask = cached_enc
        try:
            enc_cache.move_to_end(enc_key)
        except Exception:
            pass
    else:
        batch = {}
        desc_encodings = text_tokenizer(
            desc,
            return_tensors="pt",
            max_length=768,
            truncation=True,
            padding="longest",
        )
        batch["text_ids"] = desc_encodings.input_ids.to(lm_device)
        batch["text_masks"] = desc_encodings.attention_mask.to(lm_device)
        text_hidden_states, text_attention_mask = t2struct.infer_text(batch)
        if lm_device != plm_device:
            text_hidden_states = _move_tensor(text_hidden_states, plm_device).contiguous()
            text_attention_mask = _move_tensor(text_attention_mask, plm_device).contiguous()
        if enc_cache is not None:
            try:
                enc_cache[enc_key] = (text_hidden_states, text_attention_mask)
                while len(enc_cache) > 4:
                    enc_cache.popitem(last=False)
            except Exception:
                pass

    start_id = structure_tokenizer.cls_token_id
    stop_id = structure_tokenizer.eos_token_id
    pad_id = structure_tokenizer.pad_token_id
    input_ids = (torch.zeros((1)) + start_id).unsqueeze(0).to(torch.long).to(plm_device) # create batch dim
    
    return {
        "input_ids": input_ids,
        "bos_token_id": start_id,
        "eos_token_id": stop_id,
        "pad_token_id": pad_id, 
        "encoder_hidden_states": text_hidden_states,
        "encoder_attention_mask": text_attention_mask,
    }
    
def T2structGeneration(t2struct, T2structGenerationDict, T2structGenerationConfig, structure_tokenizer, num_return_sequences=1):
    sample_results = t2struct.plm.generate(
        do_sample=True,
        generation_config=T2structGenerationConfig,
        num_return_sequences=num_return_sequences,
        return_dict_in_generate=True, 
        **T2structGenerationDict
    )
    return {
        "structure": structure_tokenizer.batch_decode(TO_LIST(sample_results.sequences)),
        "structure_logp": torch.sum(sample_results.log_p, dim=-1).cpu().numpy().tolist(),
    }

def SaProtPrepareGenerationInputs(structures, desc, saprot_text_tokenizer, saprot_tokenizer, sequences=None, max_prot_length=1024, max_text_length=512):
    saprot_input = []
    if sequences is not None:
        if len(sequences) != len(structures):
            raise ValueError("The length of sequences and structures should be the same.")
        for sequence, structure in zip(sequences, structures):
            sequence = sequence.split()
            structure = structure.split()
            if len(sequence) != len(structure):
                raise ValueError("The length of sequence and structure should be the same.")
            saprot_input.append("".join(f"{aa.upper() if aa.isalpha() else '#'}{token.lower() if token.isalpha() else '#'}" for aa, token in zip(sequence, structure)))
    else:
        for structure in structures:
            saprot_input.append("#" + "#".join([i for i in structure.split() if i.isalpha() or i == "#"]))
    inputs = saprot_tokenizer(saprot_input, return_tensors="pt", max_length=max_prot_length, truncation=True, padding="max_length")

    # Dynamic 64-aligned protein width (colleague L's SaProt-T manual).
    # Keep the original max_length/truncation semantics, then crop/pad on the
    # right so the encoder attention width is a multiple of 64 on SDAA.
    longest_protein = int(inputs["attention_mask"].sum(dim=1).max().item())
    valid_width = longest_protein + 1
    attention_width = ((valid_width + 63) // 64) * 64
    protein_width = attention_width - 1
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    cur_width = input_ids.shape[1]
    if cur_width > protein_width:
        inputs["input_ids"] = input_ids[:, :protein_width]
        inputs["attention_mask"] = attention_mask[:, :protein_width]
    elif cur_width < protein_width:
        pad_len = protein_width - cur_width
        pad_id = saprot_tokenizer.pad_token_id if saprot_tokenizer.pad_token_id is not None else 0
        inputs["input_ids"] = torch.nn.functional.pad(input_ids, (0, pad_len), value=pad_id)
        inputs["attention_mask"] = torch.nn.functional.pad(attention_mask, (0, pad_len), value=0)

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    encodings = saprot_text_tokenizer(
        desc,
        padding="longest", # max_length,longest
        truncation=True,
        max_length=max_text_length,
        return_tensors="pt",
    )
    saprot_text_ids = encodings["input_ids"].to(DEVICE)
    saprot_text_masks= encodings["attention_mask"].to(DEVICE)
    return {
            "mask_prot_ids": inputs["input_ids"],
            "prot_masks": inputs["attention_mask"],
            'text_ids': saprot_text_ids,
            'text_masks': saprot_text_masks, 
            "prot_ids": None,
            "sequences": sequences
        }

def SaProtGeneration(saprot, SaProtInputDict, saprot_tokenizer, saprot_sample_type="argmax", multinomial_temperature=0.1):
    saprot_device = next(saprot.parameters()).device
    batch = {
        k: (v.to(saprot_device) if isinstance(v, torch.Tensor) and v.device != saprot_device else v)
        for k, v in SaProtInputDict.items()
    }
    with torch.no_grad():
        out = saprot(batch)
    logits = out["outputs"].logits
    bs, seq_len, vocab_size = logits.shape
    if saprot_sample_type == "multinomial":
        predicted_token = torch.multinomial(torch.softmax((logits / multinomial_temperature).reshape(-1, vocab_size), dim=-1), 1).squeeze().reshape(bs, seq_len)
    else:
        predicted_token = logits.argmax(-1)
    log_probs = nn.functional.log_softmax(logits.float(), dim=-1)
    predicted_log_probs = torch.gather(log_probs, dim=-1, index=predicted_token.unsqueeze(-1)).squeeze(-1)
    sequence_log_p = torch.sum(predicted_log_probs * batch["prot_masks"], dim=-1).to(torch.float32)
    
    predicted_token_list = list(predicted_token)
    predicted_token_list = [saprot_tokenizer.convert_ids_to_tokens(i) for i in predicted_token_list]
    sequence_token_list = []
    for tokens in predicted_token_list:
        cur_list = []
        for token in tokens[1:]:
            if token[0] == "<":
                break
            cur_list.append(token[0])
        sequence_token_list.append(cur_list)

    if SaProtInputDict.get("sequences") is not None:
        for predicted_seq, original_seq in zip(sequence_token_list, SaProtInputDict["sequences"]):
            original_seq = original_seq.split()
            if len(predicted_seq) != len(original_seq):
                raise ValueError("The predicted sequence length does not match the input sequence.")
            for i, amino_acid in enumerate(original_seq):
                if amino_acid != "#":
                    predicted_seq[i] = amino_acid.upper()

    sequence_token_list = ["".join(sequence_token) for sequence_token in sequence_token_list]

    return {
        "sequence": sequence_token_list,
        "sequence_logp": sequence_log_p.cpu().numpy().tolist(),
    }




def PinalDesign(desc, num, t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer, temperature, saprot_sample_type, multinomial_temperature=0.1):
    logger.info("Start designing...")
    # global t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer
    assert t2struct and text_tokenizer and structure_tokenizer and saprot and saprot_text_tokenizer and saprot_tokenizer, "Please call load_pinal() to load Pinal first."

    structures, structures_logp, sequences, sequences_logp = [], [], [], []
    
    # prepare input
    T2structGenerationDict = T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer)
    T2structGenerationConfig = T2structDefaultGenerationConfig(temperature)
    for _ in tqdm(range(num), desc="Designing...", total=num):

        ## t2struct generation
        t2struct_res = T2structGeneration(t2struct, T2structGenerationDict, T2structGenerationConfig, structure_tokenizer)
        structures.extend(t2struct_res["structure"])
        structures_logp.extend(t2struct_res["structure_logp"])
        
        ## SaProt-T
        SaProtInputDict = SaProtPrepareGenerationInputs(t2struct_res["structure"], desc, saprot_text_tokenizer, saprot_tokenizer)
        saprot_res = SaProtGeneration(saprot, SaProtInputDict, saprot_tokenizer, saprot_sample_type, multinomial_temperature)
        sequences.extend(saprot_res["sequence"])
        sequences_logp.extend(saprot_res["sequence_logp"])

    res = list(zip(structures, structures_logp, sequences, sequences_logp))
    res = sorted(res, key=lambda x: (x[1] + x[3]) / len(x[2]) , reverse=True)  # sort by normed logp
    
    return res

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from utils.design_utils import (
    load_pinal,
    T2structPrepareGenerationInputs,
    T2structDefaultGenerationConfig,
)
from utils.device_utils import synchronize, get_device


def sync():
    try:
        synchronize(get_device())
    except Exception as exc:
        print("SYNC_WARN", exc, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=64)
    args = ap.parse_args()

    recs = json.load(open(args.cases_json))
    cases = [{"key": r["key"], "desc": r["desc"]} for r in recs]

    t0 = time.perf_counter()
    models = load_pinal()
    sync()
    t2struct, text_tokenizer, structure_tokenizer, *_ = models
    print(f"LOAD_SEC {time.perf_counter()-t0:.3f}", flush=True)

    results = []
    for c in cases:
        key, desc = c["key"], c["desc"]
        torch.manual_seed(20261222)
        try:
            torch.sdaa.manual_seed(20261222)
        except Exception:
            pass
        gd = T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer)
        L = gd["input_ids"].shape[1]
        cfg = T2structDefaultGenerationConfig(1.0)
        cfg.min_length = L + args.steps
        cfg.max_length = L + args.steps
        ts = time.perf_counter()
        out = t2struct.plm.generate(
            do_sample=True,
            generation_config=cfg,
            num_return_sequences=5,
            return_dict_in_generate=True,
            output_logits=True,
            **gd,
        )
        sync()
        t_gen = time.perf_counter() - ts
        seqs = out.sequences
        glog = torch.stack([x.float().cpu() for x in out.logits], dim=1).numpy()  # [B, steps, V]

        plm_device = torch.device(t2struct.plm.transformer.first_device)
        ids = seqs.to(plm_device)
        attn = torch.ones_like(ids)
        enc = gd["encoder_hidden_states"]
        emask = gd["encoder_attention_mask"]
        B = ids.shape[0]
        enc_b = enc.expand(B, -1, -1).contiguous()
        emask_b = emask.expand(B, -1).contiguous()
        ts = time.perf_counter()
        with torch.no_grad():
            fout = t2struct.plm(
                input_ids=ids,
                attention_mask=attn,
                encoder_hidden_states=enc_b,
                encoder_attention_mask=emask_b,
                use_cache=False,
                return_dict=True,
            )
        sync()
        t_fwd = time.perf_counter() - ts
        elog = fout.logits[:, :-1, :].detach().float().cpu().numpy()  # [B, steps, V]
        assert glog.shape == elog.shape, (key, glog.shape, elog.shape)
        fin_g = np.isfinite(glog)
        fin_e = np.isfinite(elog)
        fin = fin_g & fin_e
        d = np.abs(glog - elog)
        dfin = d[fin]
        both_same_nonfinite = (~fin) & (glog == elog)
        one_finite = fin_g != fin_e
        pa = np.exp(elog - elog.max(-1, keepdims=True)); pa /= pa.sum(-1, keepdims=True)
        pb = np.exp(glog - glog.max(-1, keepdims=True)); pb /= pb.sum(-1, keepdims=True)
        # symmetric KL between graph and eager distributions
        kl = 0.5 * (
            np.sum(pa * (np.log(np.clip(pa, 1e-30, None)) - np.log(np.clip(pb, 1e-30, None))), -1)
            + np.sum(pb * (np.log(np.clip(pb, 1e-30, None)) - np.log(np.clip(pa, 1e-30, None))), -1)
        )
        top1a = elog.argmax(-1); top1b = glog.argmax(-1)
        rec = {
            "key": key,
            "shape": list(glog.shape),
            "gen_sec": round(t_gen, 3),
            "fwd_sec": round(t_fwd, 3),
            "max_abs_finite": float(dfin.max()) if dfin.size else 0.0,
            "mean_abs_finite": float(dfin.mean()) if dfin.size else 0.0,
            "top1_same": float((top1a == top1b).mean()),
            "kl_mean": float(kl.mean()),
            "kl_max": float(kl.max()),
            "nonfinite_g": int((~fin_g).sum()),
            "nonfinite_e": int((~fin_e).sum()),
            "same_nonfinite": int(both_same_nonfinite.sum()),
            "one_finite": int(one_finite.sum()),
            "total": int(glog.size),
        }
        results.append(rec)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
        print(
            f"GRAPH_ACC {key} max_abs={rec['max_abs_finite']:.4g} mean_abs={rec['mean_abs_finite']:.4g} "
            f"top1_same={rec['top1_same']:.6f} kl_mean={rec['kl_mean']:.3g} "
            f"kl_max={rec['kl_max']:.3g} nonfin_g={rec['nonfinite_g']} nonfin_e={rec['nonfinite_e']} "
            f"same_nonfin={rec['same_nonfinite']} onefin={rec['one_finite']} "
            f"gen={t_gen:.2f}s fwd={t_fwd:.2f}s",
            flush=True,
        )
    print("GRAPH_ACC_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()

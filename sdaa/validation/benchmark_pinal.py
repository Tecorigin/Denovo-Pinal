import os, sys, time, torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from utils.design_utils import (
    load_pinal,
    T2structPrepareGenerationInputs,
    T2structDefaultGenerationConfig,
    T2structGeneration,
    SaProtPrepareGenerationInputs,
    SaProtGeneration,
)
from utils.device_utils import synchronize, get_device


def sync():
    try:
        synchronize(get_device())
    except Exception as e:
        print("SYNC_WARN", e, flush=True)


BATCH = 5
DESC = "Actin."

t0 = time.perf_counter()
models = load_pinal()
sync()
print(f"LOAD_SEC {time.perf_counter()-t0:.3f}", flush=True)

t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer = models

ts = time.perf_counter()
gd = T2structPrepareGenerationInputs(t2struct, DESC, text_tokenizer, structure_tokenizer)
sync()
t1 = time.perf_counter()

cfg = T2structDefaultGenerationConfig(1.0)
res_s = T2structGeneration(
    t2struct,
    gd,
    cfg,
    structure_tokenizer,
    num_return_sequences=BATCH,
)
sync()
t2 = time.perf_counter()

sd = SaProtPrepareGenerationInputs(
    res_s["structure"], DESC, saprot_text_tokenizer, saprot_tokenizer
)
sync()
t3 = time.perf_counter()

res_q = SaProtGeneration(saprot, sd, saprot_tokenizer, "multinomial", 0.3)
sync()
t4 = time.perf_counter()

structures = res_s["structure"]
sequences = res_q["sequence"]
struct_logps = res_s["structure_logp"]
seq_logps = res_q["sequence_logp"]

print(
    f"BATCH {len(structures)} T2S_PREP {t1-ts:.3f} T2STRUCT {t2-t1:.3f} "
    f"SAPROT_PREP {t3-t2:.3f} SAPROT {t4-t3:.3f} TOTAL {t4-ts:.3f}",
    flush=True,
)

for i in range(len(structures)):
    st = structures[i]
    seq = sequences[i]
    print(
        f"RESULT {i}: struct_chars={len(st)} struct_tokens={len(st.split())} "
        f"seq_len={len(seq)} struct_logp={float(struct_logps[i]):.4f} "
        f"seq_logp={float(seq_logps[i]):.4f}",
        flush=True,
    )
    print(f"SEQ {i}: {seq}", flush=True)

print("BENCH_DONE", flush=True)

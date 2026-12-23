import argparse
import json
import os
import sys
import time

import torch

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
    except Exception as exc:
        print("SYNC_WARN", exc, flush=True)


def load_cases():
    cases = [
        {"key": "actin", "desc": "Actin.", "temp": 1.0,
         "saprot": "multinomial", "saprot_temp": 0.3},
    ]
    specs = [
        ("adh", "generation/adh.txt", 0.8, "argmax", 0.3),
        ("petase", "generation/petase.txt", 1.2, "multinomial", 0.3),
        ("h_protein", "generation/h_protein.txt", 1.0, "multinomial", 0.3),
        ("gfp", "generation/gfp.txt", 1.0, "multinomial", 0.1),
    ]
    for name, path, temp, sp_type, sp_temp in specs:
        with open(path) as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        for i, desc in enumerate(lines):
            key = name if len(lines) == 1 else f"{name}_{i+1}"
            cases.append({"key": key, "desc": desc, "temp": temp,
                          "saprot": sp_type, "saprot_temp": sp_temp})
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["perf", "acc"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=380)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--cases", default="")
    args = parser.parse_args()

    cases = load_cases()
    if args.cases:
        keep = set(args.cases.split(","))
        cases = [c for c in cases if c["key"] in keep]
    print("CASES", [c["key"] for c in cases], flush=True)

    t_load = time.perf_counter()
    models = load_pinal()
    sync()
    load_sec = time.perf_counter() - t_load
    t2struct, text_tokenizer, structure_tokenizer, saprot, saprot_text_tokenizer, saprot_tokenizer = models
    print(f"LOAD_SEC {load_sec:.3f}", flush=True)

    results = []
    for c in cases:
        key = c["key"]
        desc = c["desc"]
        torch.manual_seed(1234)
        try:
            torch.sdaa.manual_seed(1234)
        except Exception:
            pass
        sync()

        ts = time.perf_counter()
        gd = T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer)
        sync()
        t1 = time.perf_counter()

        cfg = T2structDefaultGenerationConfig(c["temp"] if args.mode == "perf" else 1.0)
        if args.mode == "acc":
            L = gd["input_ids"].shape[1]
            cfg.min_length = L + args.steps
            cfg.max_length = L + args.steps
            torch.manual_seed(20261222)
            try:
                torch.sdaa.manual_seed(20261222)
            except Exception:
                pass

        res_s = T2structGeneration(
            t2struct, gd, cfg, structure_tokenizer,
            num_return_sequences=args.batch,
        )
        sync()
        t2 = time.perf_counter()

        sd = SaProtPrepareGenerationInputs(
            res_s["structure"], desc, saprot_text_tokenizer, saprot_tokenizer
        )
        sync()
        t3 = time.perf_counter()

        res_q = SaProtGeneration(
            saprot, sd, saprot_tokenizer,
            "argmax" if args.mode == "acc" else c["saprot"],
            c["saprot_temp"],
        )
        sync()
        t4 = time.perf_counter()

        structures = res_s["structure"]
        sequences = res_q["sequence"]
        struct_logps = [float(x) for x in res_s["structure_logp"]]
        seq_logps = [float(x) for x in res_q["sequence_logp"]]
        rec = {
            "key": key,
            "desc": desc,
            "batch": args.batch,
            "mode": args.mode,
            "load_sec": round(load_sec, 3),
            "t2s_prep_sec": round(t1 - ts, 3),
            "t2s_sec": round(t2 - t1, 3),
            "saprot_prep_sec": round(t3 - t2, 3),
            "saprot_sec": round(t4 - t3, 3),
            "e2e_sec": round(t4 - ts, 3),
            "struct_tokens": [len(s.split()) for s in structures],
            "struct_chars": [len(s) for s in structures],
            "seq_lens": [len(q) for q in sequences],
            "struct_logp": struct_logps,
            "seq_logp": seq_logps,
            "structures": structures,
            "sequences": sequences,
        }
        results.append(rec)
        with open(args.out, "w") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
        print(
            f"CASE {key} T2S {rec['t2s_sec']:.3f}s SAP {rec['saprot_sec']:.3f}s "
            f"E2E {rec['e2e_sec']:.3f}s struct_tok={rec['struct_tokens']} "
            f"seq_len={rec['seq_lens']} struct_logp={struct_logps} "
            f"seq_logp={seq_logps}",
            flush=True,
        )
    print("SUITE_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()

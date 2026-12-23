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

from utils.design_utils import load_pinal, T2structPrepareGenerationInputs
from utils.device_utils import synchronize, get_device


def sync():
    try:
        synchronize(get_device())
    except Exception as exc:
        print("SYNC_WARN", exc, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structures", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--cases", default="")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    recs = json.load(open(args.structures))
    if args.cases:
        keep = set(args.cases.split(","))
        recs = [r for r in recs if r["key"] in keep]

    t0 = time.perf_counter()
    models = load_pinal()
    sync()
    t2struct, text_tokenizer, structure_tokenizer, *_ = models
    print(f"LOAD_SEC {time.perf_counter()-t0:.3f}", flush=True)

    summary = []
    for rec in recs:
        key = rec["key"]
        desc = rec["desc"]
        structs = rec["structures"]
        ids_rows = []
        for s in structs:
            ids = structure_tokenizer(s, add_special_tokens=False)["input_ids"]
            ids_rows.append(ids)
        lengths = [len(x) for x in ids_rows]
        assert len(set(lengths)) == 1, (key, lengths)
        Ld = lengths[0]
        ids = torch.tensor(ids_rows, dtype=torch.long)

        gd = T2structPrepareGenerationInputs(t2struct, desc, text_tokenizer, structure_tokenizer)
        plm_device = torch.device(t2struct.plm.transformer.first_device)
        ids = ids.to(plm_device)
        attn = torch.ones_like(ids)
        enc = gd["encoder_hidden_states"]
        emask = gd["encoder_attention_mask"]
        B = ids.shape[0]
        enc_b = enc.expand(B, -1, -1).contiguous()
        emask_b = emask.expand(B, -1).contiguous()
        sync()
        ts = time.perf_counter()
        with torch.no_grad():
            out = t2struct.plm(
                input_ids=ids,
                attention_mask=attn,
                encoder_hidden_states=enc_b,
                encoder_attention_mask=emask_b,
                use_cache=False,
                return_dict=True,
            )
        sync()
        dt = time.perf_counter() - ts
        logits = out.logits.detach().to(torch.float32).cpu().numpy()
        np.save(os.path.join(args.outdir, f"logits_{key}.npy"), logits)
        logp = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1).cpu().numpy()
        target = ids[:, 1:].cpu().numpy()
        nll = [float(sum(-logp[i, j, target[i, j]] for j in range(Ld - 1))) for i in range(B)]
        top1 = logits[:, :-1, :].argmax(-1)
        agree_next = [float((top1[i] == target[i]).mean()) for i in range(B)]
        item = {
            "key": key,
            "shape": list(logits.shape),
            "forward_sec": round(dt, 3),
            "nll_sum": nll,
            "top1_match_true": agree_next,
        }
        summary.append(item)
        with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"TF {key} shape={logits.shape} forward={dt:.3f}s nll_sum={nll} "
              f"top1_true={agree_next}", flush=True)
    print("TF_DONE", args.outdir, flush=True)


if __name__ == "__main__":
    main()

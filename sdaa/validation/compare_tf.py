import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--opt", required=True)
    args = ap.parse_args()
    refs = json.load(open(os.path.join(args.ref, "summary.json")))
    opts = json.load(open(os.path.join(args.opt, "summary.json")))
    ref_map = {r["key"]: r for r in refs}
    opt_keys = [r["key"] for r in opts]
    print(f"{'case':12s} {'shape':16s} {'max_abs':>10s} {'mean_abs':>10s} "
          f"{'top1_same':>10s} {'top5_same':>10s} {'kl_mean':>10s} "
          f"{'nll_ref':>10s} {'nll_opt':>10s} {'nll_diff':>10s} "
          f"{'fwd_ref':>8s} {'fwd_opt':>8s}")
    all_ok = True
    for k in opt_keys:
        a = np.load(os.path.join(args.ref, f"logits_{k}.npy"))
        b = np.load(os.path.join(args.opt, f"logits_{k}.npy"))
        if a.shape != b.shape:
            print(k, "SHAPE_MISMATCH", a.shape, b.shape)
            all_ok = False
            continue
        d = np.abs(a - b)
        max_abs = float(d.max())
        mean_abs = float(d.mean())
        pa = np.exp(a - a.max(-1, keepdims=True)); pa /= pa.sum(-1, keepdims=True)
        pb = np.exp(b - b.max(-1, keepdims=True)); pb /= pb.sum(-1, keepdims=True)
        kl = float(np.mean(np.sum(pa * (np.log(np.clip(pa, 1e-30, None)) - np.log(np.clip(pb, 1e-30, None))), -1)))
        top1a = a.argmax(-1); top1b = b.argmax(-1)
        top1_same = float((top1a == top1b).mean())
        ta = np.argsort(-a, axis=-1)[..., :5]; tb = np.argsort(-b, axis=-1)[..., :5]
        top5_set = float(np.mean([set(x.tolist()) == set(y.tolist())
                                  for x, y in zip(ta.reshape(-1, 5), tb.reshape(-1, 5))]))
        ra, rb = ref_map[k], next(r for r in opts if r["key"] == k)
        nll_ref = float(np.mean(ra["nll_sum"]))
        nll_opt = float(np.mean(rb["nll_sum"]))
        print(f"{k:12s} {str(a.shape):16s} {max_abs:10.4g} {mean_abs:10.4g} "
              f"{top1_same:10.6f} {top5_set:10.6f} {kl:10.3g} "
              f"{nll_ref:10.4f} {nll_opt:10.4f} {abs(nll_ref-nll_opt):10.4g} "
              f"{ra['forward_sec']:8.2f} {rb['forward_sec']:8.2f}")
    print("TF_COMPARE_DONE")


if __name__ == "__main__":
    main()

import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--opt", required=True)
    args = ap.parse_args()
    ref = {r["key"]: r for r in json.load(open(args.ref))}
    opt = {r["key"]: r for r in json.load(open(args.opt))}
    keys = [k for k in opt if k in ref]
    print(f"{'case':12s} {'struct_eq':>9s} {'struct_maxdiff':>14s} {'seq_eq':>9s} "
          f"{'seq_identity':>12s} {'seq_logp_maxdiff':>17s} "
          f"{'ref_t2s':>9s} {'opt_t2s':>9s} {'ref_e2e':>9s} {'opt_e2e':>9s} {'speedup':>8s}")
    all_ok = True
    for k in keys:
        a, b = ref[k], opt[k]
        s_eq = a["structures"] == b["structures"]
        q_eq = a["sequences"] == b["sequences"]
        ident = []
        for qa, qb in zip(a["sequences"], b["sequences"]):
            same = sum(x == y for x, y in zip(qa, qb))
            ident.append(same / max(1, len(qa)))
        ident_min = min(ident) if ident else 0.0
        had = 0.0
        if len(a["struct_logp"]) == len(b["struct_logp"]):
            had = max(abs(x - y) for x, y in zip(a["struct_logp"], b["struct_logp"]))
        q_had = 0.0
        if len(a["seq_logp"]) == len(b["seq_logp"]):
            q_had = max(abs(x - y) for x, y in zip(a["seq_logp"], b["seq_logp"]))
        speed = a["e2e_sec"] / b["e2e_sec"] if b["e2e_sec"] else 0.0
        print(f"{k:12s} {str(s_eq):>9s} {had:14.6g} {str(q_eq):>9s} {ident_min:12.4f} "
              f"{max(had, q_had):17.6g} {a['t2s_sec']:9.2f} {b['t2s_sec']:9.2f} "
              f"{a['e2e_sec']:9.2f} {b['e2e_sec']:9.2f} {speed:7.3f}x")
        if not s_eq or not q_eq:
            all_ok = False
        # detail for mismatches
        for i, (sa, sb) in enumerate(zip(a["structures"], b["structures"])):
            if sa != sb:
                print(f"  STRUCT_DIFF {k}[{i}] ref_len={len(sa.split())} opt_len={len(sb.split())}")
                break
        for i, (qa, qb) in enumerate(zip(a["sequences"], b["sequences"])):
            if qa != qb:
                first = next((j for j, (x, y) in enumerate(zip(qa, qb)) if x != y), min(len(qa), len(qb)))
                print(f"  SEQ_DIFF {k}[{i}] first={first} ref_len={len(qa)} opt_len={len(qb)}")
                break
    print("ALL_EXACT", all_ok)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Turn benchmark results into a scaling-efficiency table.

Scaling efficiency (weak scaling) = per-GPU throughput at N GPUs divided by
per-GPU throughput at the baseline GPU count. 100% means adding GPUs adds
throughput linearly; the gap is communication that is not hidden by compute.

    python scripts/scaling_report.py results/bench.jsonl --baseline-world 8
"""

import argparse
import json
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--baseline-world", type=int, default=None, help="default: smallest world size per group")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.results) if l.strip()]
    # Group runs that differ only in world size / dp.
    key = lambda r: (r["model"], r["tp"], r["seq_len"], r["micro_batch"], r["ac"], r.get("compile", False),
                     r.get("prefetch_depth", 1), r["gpu"])
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)

    for k, rs in groups.items():
        rs.sort(key=lambda r: r["world"])
        base_world = args.baseline_world or rs[0]["world"]
        base = next((r for r in rs if r["world"] == base_world), None)
        model, tp, seq, mb, ac, comp, pf, gpu = k
        print(f"\n{model} | tp {tp} | seq {seq} | micro-batch {mb} | AC {ac} | compile {comp} | "
              f"prefetch {pf} | {gpu}")
        print(f"{'GPUs':>5} {'dp':>4} {'global batch':>13} {'tok/s':>12} {'tok/s/GPU':>10} {'MFU':>6} "
              f"{'mem GiB':>8} {'scaling eff':>12}")
        for r in rs:
            eff = r["tokens_per_s_per_gpu"] / base["tokens_per_s_per_gpu"] if base else float("nan")
            print(f"{r['world']:5d} {r['dp']:4d} {r['global_batch_tokens']:13,} {r['tokens_per_s']:12,.0f} "
                  f"{r['tokens_per_s_per_gpu']:10,.0f} {r['mfu']:6.1%} {r['max_mem_gib']:8.1f} {eff:12.1%}")


if __name__ == "__main__":
    main()

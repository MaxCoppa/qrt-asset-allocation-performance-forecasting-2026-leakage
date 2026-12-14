"""Reproduce the V1 sparse-panel and masked-return diagnostics."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from reconstruction import (
    load_panel,
    normalize_by_group,
    build_graph,
    reconstruct,
    count_metrics,
    summarize,
    infer_training_chains,
    sample_sparse_panels,
)


def evaluate(panel, normalized, ids, threshold=0.35, masked=False, wrong_lag=False):
    edges = build_graph(normalized, ids, masked, threshold)
    values, covered = reconstruct(panel, edges, ids, masked, wrong_lag=wrong_lag)
    return count_metrics(panel, ids, values, covered, masked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tr = load_panel(args.train, args.labels)
    ztr = normalize_by_group(tr)
    chains, links = infer_training_chains(ztr)
    print(
        f"Training links: {len(links)}; path lengths: {sorted(map(len, chains), reverse=True)}",
        flush=True,
    )
    te = load_panel(args.test)
    zte = normalize_by_group(te)
    test_ids = np.arange(len(te.dates))
    rng = np.random.default_rng(123)
    panels = sample_sparse_panels(chains, rng, 16, 20)
    results = []
    for threshold in [0.25, 0.35, 0.45, 0.55, 0.65]:
        pooled = sum(
            (evaluate(tr, ztr, ids, threshold) for ids in panels),
            np.zeros(5, dtype=int),
        )
        results.append(
            {"experiment": "sparse_16_20", "threshold": threshold, **summarize(pooled)}
        )
        results.append(
            {
                "experiment": "masked_test_RET1",
                "threshold": threshold,
                **summarize(evaluate(te, zte, test_ids, threshold, masked=True)),
            }
        )
    for low, high in [(18, 22), (20, 25), (23, 30)]:
        panels = sample_sparse_panels(chains, rng, low, high)
        pooled = sum((evaluate(tr, ztr, ids) for ids in panels), np.zeros(5, dtype=int))
        results.append(
            {
                "experiment": f"sparse_{low}_{high}",
                "threshold": 0.35,
                **summarize(pooled),
            }
        )
    results.append(
        {
            "experiment": "masked_test_wrong_lag",
            "threshold": 0.35,
            **summarize(evaluate(te, zte, test_ids, masked=True, wrong_lag=True)),
        }
    )
    table = pd.DataFrame(results)
    table.to_csv(args.out / "validation.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

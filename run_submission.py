"""Reproduce V1 from X_test alone; no external inputs or trained model."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
from pathlib import Path
import hashlib
from reconstruction import (
    load_panel,
    normalize_by_group,
    build_graph,
    reconstruct,
    make_submission,
    edge_table,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = load_panel(args.test)
    edges = build_graph(normalize_by_group(panel))
    values, covered = reconstruct(panel, edges)
    submission = make_submission(panel, values)
    assert submission.ROW_ID.is_unique and len(submission) == len(panel.rows)
    assert submission.ROW_ID.equals(panel.rows.ROW_ID)
    assert submission.prediction.isin([0, 1]).all()
    path = args.out / "submission.csv"
    submission.to_csv(path, index=False)
    edge_table(panel, edges).to_csv(args.out / "edges.csv", index=False)
    print(
        f"{len(submission):,} rows | {len(edges)} edges | "
        f"{covered[panel.date_index, panel.allocation_index].mean():.4%} assigned coverage"
    )
    print(f"SHA-256: {hashlib.sha256(path.read_bytes()).hexdigest()}")
    print(path)


if __name__ == "__main__":
    main()

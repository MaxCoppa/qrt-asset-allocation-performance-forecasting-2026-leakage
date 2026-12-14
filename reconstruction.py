"""Dataset-only reconstruction of anonymized QRT snapshots (V1)."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

RET = [f"RET_{k}" for k in range(1, 21)]
VOL = [f"SIGNED_VOLUME_{k}" for k in range(1, 21)]
GROUPS = (1, 2, 3, 4)
PAIR_THRESHOLD = 0.35
GROUP_THRESHOLD = 0.20


@dataclass
class Panel:
    rows: pd.DataFrame
    dates: np.ndarray
    allocations: np.ndarray
    groups: np.ndarray
    date_index: np.ndarray
    allocation_index: np.ndarray
    returns: np.ndarray
    volumes: np.ndarray
    targets: np.ndarray | None


def load_panel(path: str | Path, labels: str | Path | None = None) -> Panel:
    """Create [snapshot, lag, allocation] arrays; lag index 0 is RET_1."""
    cols = ["ROW_ID", "TS", "ALLOCATION", "GROUP"] + RET + VOL
    df = pd.read_csv(path, usecols=cols, dtype={c: "float32" for c in RET + VOL})
    if not df.ROW_ID.is_unique or df.duplicated(["TS", "ALLOCATION"]).any():
        raise ValueError("Duplicate row ID or snapshot/allocation pair")
    dates, di = np.unique(df.TS, return_inverse=True)
    allocations, ai = np.unique(df.ALLOCATION, return_inverse=True)
    grouped = df.groupby("ALLOCATION").GROUP
    if (grouped.nunique() != 1).any():
        raise ValueError("An allocation changes group")
    groups = grouped.first().reindex(allocations).to_numpy()
    if set(groups) != set(GROUPS):
        raise ValueError("Expected four groups numbered 1–4")
    r = np.full((len(dates), 20, len(allocations)), np.nan, np.float32)
    v = r.copy()
    r[di, :, ai] = df[RET].to_numpy()
    v[di, :, ai] = df[VOL].to_numpy()
    y = None
    if labels is not None:
        label = pd.read_csv(labels).set_index("ROW_ID").target
        if not label.index.is_unique or not df.ROW_ID.isin(label.index).all():
            raise ValueError("Missing or duplicated labels")
        y = np.full((len(dates), len(allocations)), np.nan, np.float32)
        y[di, ai] = label.reindex(df.ROW_ID).to_numpy()
    return Panel(
        df[["ROW_ID", "TS", "ALLOCATION", "GROUP"]].copy(),
        dates,
        allocations,
        groups,
        di,
        ai,
        r,
        v,
        y,
    )


def normalize_by_group(panel: Panel):
    """Center observed allocations, zero-fill missing, then L2-normalize.

    Dot products are Pearson correlations for complete shared groups. With
    missing entries they are zero-filled normalized similarities instead.
    Keep float32 operations to reproduce the original implementation.
    """
    channels = []
    for arr in (panel.returns, panel.volumes):
        normalized = []
        for group in GROUPS:
            u = arr[:, :, panel.groups == group].copy()
            u -= np.nansum(u, axis=2, keepdims=True) / np.maximum(
                1, np.isfinite(u).sum(axis=2, keepdims=True)
            )
            u = np.nan_to_num(u).astype("float32")
            u /= np.maximum(np.linalg.norm(u, axis=2, keepdims=True), 1e-12)
            normalized.append(u)
        channels.append(normalized)
    return channels


def matching_scores(normalized, ids=None, masked=False):
    """Scores [offset, group, source, donor] for directed snapshot pairs.

    For masked validation, RET_1 is never used to build matching scores,
    and offsets stop at 19 so the RET_1 proxy remains in the donor window.
    """
    if ids is None:
        ids = np.arange(len(normalized[0][0]))
    k = len(ids)
    offsets = np.arange(15, 20 if masked else 21)
    scores = np.zeros((len(offsets), 4, k, k))
    endpoint = np.zeros((4, k, k))
    for j in range(4):
        v = normalized[1][j][ids]
        r = normalized[0][j][ids]
        # Source VOL_2:4 and donor VOL_18:20; excludes potentially absent VOL_1.
        u = v[:, 1:4].mean(1)
        b = v[:, 17:20].mean(1)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
        endpoint[j] = u @ b.T
        for oi, h in enumerate(offsets):
            start = int(masked)
            overlap = 20 - h - start
            r_sim = (
                np.mean([r[:, a] @ r[:, a + h].T for a in range(start, 20 - h)], axis=0)
                if overlap > 0
                else np.zeros((k, k))
            )
            volume_lags = list(range(1, 20 - h))
            v_sim = (
                np.mean([v[:, a] @ v[:, a + h].T for a in volume_lags], axis=0)
                if volume_lags
                else endpoint[j]
            )
            scores[oi, j] = (
                0.55 * r_sim + 0.25 * v_sim + 0.20 * endpoint[j]
                if overlap > 0
                else 0.45 * v_sim + 0.45 * endpoint[j] - 0.05
            )
    return offsets, scores, endpoint


@dataclass
class Edge:
    source: int  # index within the selected panel, not a date suffix
    donor: int
    score: float
    offsets: np.ndarray
    group_scores: np.ndarray
    endpoint_scores: np.ndarray


def build_graph(normalized, ids=None, masked=False, threshold=PAIR_THRESHOLD):
    """Greedy directed path forest: max one predecessor/successor, no cycles."""
    if ids is None:
        ids = np.arange(len(normalized[0][0]))
    offsets, scores, endpoint = matching_scores(normalized, ids, masked)
    best_offset = scores.argmax(0)
    group_score = scores.max(0)
    pair_score = np.sort(group_score, axis=0)[-3:].mean(0)
    np.fill_diagonal(pair_score, -2)
    successor, used, edges = {}, set(), []
    k = len(ids)
    for ix in np.argsort(pair_score.ravel())[::-1]:
        i, j = divmod(int(ix), k)
        if pair_score[i, j] < threshold:
            break
        if i in successor or j in used:
            continue
        z = j
        while z in successor:
            z = successor[z]
        if z == i:
            continue
        successor[i] = j
        used.add(j)
        edges.append(
            Edge(
                i,
                j,
                float(pair_score[i, j]),
                offsets[best_offset[:, i, j]],
                group_score[:, i, j],
                endpoint[:, i, j],
            )
        )
    return edges


def reconstruct(
    panel,
    edges,
    ids=None,
    masked=False,
    group_threshold=GROUP_THRESHOLD,
    wrong_lag=False,
):
    """Return donor values with own-return fallback and an assigned-donor mask.

    If source is t and donor t+d, donor RET_d proxies TARGET_t.
    For the masked proxy task RET_1_t, use donor RET_(d+1), or RET_d
    for the intentionally misaligned control. No targets are accessed here.
    """
    if ids is None:
        ids = np.arange(len(panel.dates))
    out = panel.returns[ids, int(masked)].copy()
    covered = np.zeros_like(out, dtype=bool)
    for e in edges:
        for k, h in enumerate(e.offsets):
            if e.group_scores[k] < group_threshold:
                continue
            ix = panel.groups == k + 1
            lag_index = int(h) - 1 + int(masked and not wrong_lag)
            donor = panel.returns[ids[e.donor], lag_index, ix]
            good = np.isfinite(donor)
            out[e.source, ix] = np.where(good, donor, out[e.source, ix])
            covered[e.source, ix] = good
    return out, covered


def edge_table(panel, edges, ids=None):
    if ids is None:
        ids = np.arange(len(panel.dates))
    return pd.DataFrame(
        [
            {
                "earlier": panel.dates[ids[e.source]],
                "later": panel.dates[ids[e.donor]],
                "score": e.score,
                **{f"offset_g{k+1}": int(h) for k, h in enumerate(e.offsets)},
                **{f"score_g{k+1}": float(z) for k, z in enumerate(e.group_scores)},
            }
            for e in edges
        ]
    )


def make_submission(panel, values):
    p = values[panel.date_index, panel.allocation_index]
    return pd.DataFrame(
        {"ROW_ID": panel.rows.ROW_ID, "prediction": (p > 0).astype(int)}
    )


def count_metrics(panel, ids, values, covered, masked=False):
    """Counts are pooled across rows; labels are only used here, for scoring."""
    truth = panel.returns[ids, 0] if masked else panel.targets[ids]
    fallback = panel.returns[ids, int(masked)]
    valid = np.isfinite(truth)
    hit = (values > 0) == (truth > 0)
    return np.array(
        [
            valid.sum(),
            (covered & valid).sum(),
            (hit & valid).sum(),
            (hit & covered & valid).sum(),
            (((fallback > 0) == (truth > 0)) & valid).sum(),
        ],
        dtype=np.int64,
    )


def summarize(counts):
    n, c, h, hc, fb = counts
    return {
        "rows": int(n),
        "assigned_rows": int(c),
        "hits": int(h),
        "assigned_hits": int(hc),
        "coverage": c / max(n, 1),
        "accuracy": h / max(n, 1),
        "assigned_accuracy": hc / max(c, 1),
        "fallback_accuracy": fb / max(n, 1),
    }


def infer_training_chains(normalized, threshold=0.89, min_length=21):
    """Infer adjacent training snapshots using long return/volume overlaps.

    Retain reciprocal best matches with at least one strong group. Paths are
    approximate chronology, not ground-truth calendar dates.
    """
    n = len(normalized[0][0])
    strongest = np.full((n, n), -np.inf, dtype=np.float32)
    for r, v in zip(*normalized):
        left = np.ascontiguousarray(r[:, :19]).reshape(n, -1)
        right = np.ascontiguousarray(r[:, 1:]).reshape(n, -1)
        r_score = left @ right.T / 19
        left = np.ascontiguousarray(v[:, 1:19]).reshape(n, -1)
        right = np.ascontiguousarray(v[:, 2:]).reshape(n, -1)
        v_score = left @ right.T / 18
        np.maximum(strongest, np.minimum(r_score, v_score), out=strongest)
    np.fill_diagonal(strongest, -1)
    best, back = strongest.argmax(1), strongest.argmax(0)
    successors = {
        i: int(j)
        for i, j in enumerate(best)
        if back[j] == i and strongest[i, j] > threshold
    }
    previous, seen, chains = set(successors.values()), set(), []
    for i in range(n):
        if i in previous:
            continue
        chain = []
        while i not in seen:
            chain.append(i)
            seen.add(i)
            if i not in successors:
                break
            i = successors[i]
        if len(chain) >= min_length:
            chains.append(chain)
    return chains, successors


def sample_sparse_panels(chains, rng, low, high, repeats=5):
    """Sample path positions with integer gaps in [low, high], inclusive."""
    panels = []
    for _ in range(repeats):
        ids = []
        for chain in chains:
            initial_phase_upper = 20 if (low, high) == (16, 20) else high + 1
            pos = int(rng.integers(0, min(initial_phase_upper, len(chain))))
            # V1 used an initial phase in [0, 19] for the 16–20 setting;
            # wider-gap settings use [0, high]. Preserve that exact convention.
            while pos < len(chain):
                ids.append(chain[pos])
                pos += int(rng.integers(low, high + 1))
        panels.append(np.array(ids, dtype=int))
    return panels

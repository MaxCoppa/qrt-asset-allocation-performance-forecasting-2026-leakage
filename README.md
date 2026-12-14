# qrt-temporal-reconstruction

Investigating potential temporal information leakage in anonymized asset allocation returns — QRT Data Challenge 2026.

[Challenge description](https://challengedata.ens.fr/challenges/167)

## Motivation

Following my work on [forecasting methods for the 2025 QRT Data Challenge](https://github.com/MaxCoppa/qrt-asset-allocation-performance-forecasting), I approached the 2026 edition from a different perspective.

Preliminary forecasting experiments achieved approximately 51–52% directional accuracy under purged validation, while I observed leaderboard scores above 80%. This discrepancy motivated an investigation into potential sources of temporal information leakage in the anonymized dataset.

The central question is whether overlapping historical windows can reveal the relative chronology of the snapshots and contain information about earlier prediction targets.

The objective is to identify and empirically validate this mechanism using only the challenge data, rather than to develop another forecasting model. The investigation does not establish how other leaderboard submissions were generated.

## Challenge

Predict the sign of the next return using historical returns, signed volumes and portfolio turnover.

A prospective forecast can use only information available at the prediction time. If a later snapshot contains a historical observation corresponding to an earlier target, recovering that observation constitutes retrospective reconstruction, not forecasting.

---

## Data

| Dataset | Dates | Observations |
| --- | ---: | ---: |
| Train | 2,522 | 527,073 |
| Test | 120 | 31,870 |

- 278 allocations across 4 groups.
- `RET_1`, ..., `RET_20`: historical returns.
- `SIGNED_VOLUME_1`, ..., `SIGNED_VOLUME_20`: historical signed volumes.
- `MEDIAN_DAILY_TURNOVER`: portfolio turnover (not used by the final method).
- `TS`: anonymized timestamp; `ALLOCATION`, `GROUP`: portfolio identifiers.

## Preliminary Insights

Earlier forecasting experiments on five purged date-grouped development folds (629 snapshots, 159,350 rows) yielded the following results:

| Forecasting baseline | Directional accuracy |
| --- | ---: |
| Fold-local majority | 50.40% |
| Row-history ridge | 51.68% |
| Cross-sectional panel ridge | 51.89% |
| Best tested specification (volume completion) | 51.93% |

These results are from earlier exploratory experiments, not reproduced by the scripts in this repository. They are development estimates, not an untouched holdout or a leaderboard comparison under identical conditions.

The structural investigation then focused on three observations:

- Historical windows overlap in training, but the numerical returns for an aligned session can differ across snapshots.
- Signed volumes provide complementary information for identifying temporal neighbours.
- Relative offsets may differ across allocation groups.

**Hypothesis:** if short overlaps can be identified in the test panel, later snapshots may provide noisy measurements of earlier targets.

---

## Methodology

### Cross-sectional Matching

For each timestamp, lag and allocation group, center the observed return and signed-volume vectors, fill missing centered values with zero and normalize by their L2 norm.

For a candidate pair of snapshots $(A,B)$ separated by $d$ sessions, compare the historical profiles at lags $k$ and $k+d$.

The matching score combines three components:

- $R$: return similarity over overlapping observations.
- $V$: signed-volume similarity over overlapping observations (excluding source lag 1).
- $E$: endpoint-volume similarity between source lags 2–4 and donor lags 18–20.

$$ S_g(A,B,d)=0.55R+0.25V+0.20E $$

Without return overlap, the score becomes $0.45V+0.45E-0.05$, using $V=E$ when no volume overlap remains.

Offsets from 15 to 20 sessions are evaluated independently for each group. The global pair score is the mean of the three highest group scores.

### Temporal Graph Reconstruction

Construct a directed graph by greedily selecting the strongest pairs, subject to:

- Minimum pair score of 0.35.
- At most one predecessor and one successor per snapshot.
- No directed cycles.

The graph shares a successor across groups but allows group-specific offsets.

### Target Reconstruction

If $B$ follows $A$ by $d_g$ sessions for group $g$:

$$ \widehat{y}_{i,A}=\mathbb{1}\left[RET_{d_g,i,B}>0\right] $$

Use the donor return when available and the group score is at least 0.20. Otherwise, use the sign of the allocation's own `RET_1`.

The final submission is generated from `X_test` alone. Training labels are used for validation only; the matching rules are exploratory heuristics.

---

## Validation

To test the hypothesis independently of the public leaderboard score, two complementary retrospective diagnostics were conducted:

- **Sparse training panels:** infer adjacent snapshots from long historical overlaps, sample panels with varying gaps and reconstruct their targets using only the retained snapshots. Five sampled panels per gap range.
- **Masked history:** hide `RET_1` across the test panel before matching, reconstruct it from the inferred successor's `RET_(d+1)` and compare against a wrong-lag control (`RET_d`).

| Experiment | Directional accuracy |
| --- | ---: |
| Sparse panels — gaps 16–20 | 73.35% |
| Sparse panels — gaps 18–22 | 65.66% |
| Sparse panels — gaps 20–25 | 55.25% |
| Sparse panels — gaps 23–30 | 52.24% |
| Masked `RET_1` | 59.01% |
| Wrong-lag control | 50.98% |

Reconstruction accuracy falls as the gaps widen. The correctly aligned masked-history reconstruction outperforms the wrong-lag control by 8.04 percentage points, consistent with the temporal-overlap hypothesis.

---

## Evidence of Potential Temporal Leakage

- 115 inferred temporal connections across 120 test snapshots.
- 92.78% of test rows assigned a donor (not necessarily a correct match).
- Masked-history accuracy of 59.01%, versus 50.98% under incorrect lag alignment.
- Retrospective reconstruction achieved a reported public leaderboard accuracy of 66.75% (0.6675). The original 31,870 predictions are reproduced byte for byte.

Together, the sparse-panel and masked-history experiments support the hypothesis that relative temporal information can be recovered from the anonymized panel. The leaderboard result is an additional diagnostic, not an estimate of prospective forecasting ability.

### Key Lessons

- Anonymizing timestamp identifiers does not necessarily remove temporal information from overlapping histories.
- Cross-sectional return and volume profiles can remain informative despite changes in numerical values.
- Structural investigation and negative controls can reveal weaknesses that conventional forecasting benchmarks miss.

### Limitations

- Inferred paths and offsets are not independently verified calendars. Donor assignment does not guarantee correct alignment.
- The sparse panels reuse dates; the masked-history task is a proxy, not an independent test of target accuracy. Matching parameters are exploratory heuristics.
- The public score does not establish the private score, the source of other competitors' results, or the absence of alternative explanations.
- The method uses later snapshots and is deliberately retrospective. No external market data or calendar information is used, but competition permission for this use of test histories remains unconfirmed.

This repository documents a potential evaluation vulnerability. It is not a proposed live trading strategy or a claim of compliant forecasting performance. Confirm the challenge rules and data-sharing permissions before publishing the full reproduction artifacts or submitting reconstruction-based predictions.

---

## Project Structure

- [`reconstruction.py`](reconstruction.py): panel construction, similarity measures, graph reconstruction and target estimation.
- [`run_submission.py`](run_submission.py): generate the submission from `X_test`.
- [`validate.py`](validate.py): sparse-panel and masked-history experiments.
- [`notebooks/01_temporal_matching.ipynb`](notebooks/01_temporal_matching.ipynb): matching methodology and reconstruction.
- [`notebooks/02_validation.ipynb`](notebooks/02_validation.ipynb): empirical validation.
- [`data/`](data/): original challenge data (not distributed).
- `results/`: locally generated reference predictions, temporal edges and [aggregate validation metrics](results/validation.csv).

## Reproduction

Install the dependencies (tested with Python 3.13.5):

```bash
pip install -r requirements.txt
```

Place the original challenge CSVs in `data/` (see [data/README.md](data/README.md)).

```bash
python run_submission.py --test data/X_test_1zTtEnD.csv

python validate.py \
    --train data/X_train_9xQjqvZ.csv \
    --labels data/y_train_Ppwhaz8.csv \
    --test data/X_test_1zTtEnD.csv
```

The scripts write their outputs to `results/`. For the notebooks, run `jupyter lab` from the repository root. No GPU or external data is required. Raw challenge data and row-level reconstruction outputs are excluded from Git by default; review notebook outputs before public sharing.

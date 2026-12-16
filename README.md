# QRT ENS Data Challenge 2026 - Temporal Leakage Investigation

## Motivation

Following my work on the [2025 QRT ENS Data Challenge](https://github.com/MaxCoppa/qrt-asset-allocation-performance-forecasting), where I developed a comprehensive forecasting pipeline with particular emphasis on experimentation and evaluation, I approached the [2026 edition](https://challengedata.ens.fr/challenges/167) from a different perspective.

While my initial forecasting experiments achieved approximately 51–52% directional accuracy under purged validation, leaderboard scores exceeded 80%. This discrepancy motivated an investigation into potential sources of information leakage.

This repository primarily focuses on **temporal leakage investigation and retrospective target retrieval using the supplied challenge data**.

**Final private leaderboard: 0.823 accuracy - 30th / 2,078 participants (top 1.5%, December 16, 2026).**

## Temporal reconstruction

Although timestamps are anonymized, snapshots may share historical observations. Identifying these overlaps allows us to infer their relative chronology and recover information about earlier targets.

For example, if snapshot B occurs 18 sessions after snapshot A:

| Snapshot A | Snapshot B |
|---|---|
| RET_1 | RET_19 |
| RET_2 | RET_20 |
| Unknown target | RET_18 |

The reconstruction methodology consists of:

- Comparing normalized cross-sectional returns and signed volumes across snapshots.
- Estimating temporal offsets independently for each allocation group.
- Constructing a directed temporal graph from the strongest matching pairs.
- Retrieving earlier targets from the aligned historical returns of later snapshots.

The methodology is evaluated through sparse training panels and masked-return experiments. Using only the supplied challenge data, this approach achieves a **private leaderboard accuracy of 0.6769**.

## Extended AI-assisted research

Through an extensive research dialogue with **GPT-6.2 Astra as an AI research collaborator with access to external web data**, I explored additional structural properties of the dataset.

Through successive hypotheses and empirical experiments, the AI identified candidate trading calendars and relevant historical equity returns from Japan, Hong Kong, South Korea and mainland China. These external observations were used to estimate allocation exposures and reconstruct returns that could not be directly retrieved from overlapping historical windows.

This extended investigation achieved **0.81 public accuracy and 0.823 private accuracy**, ranking 30th out of 2,078 participants on the final private leaderboard. The corresponding methodology is not included in this repository.

## Notebooks

- [Temporal leakage investigation](notebooks/01_temporal_leakage_investigation.ipynb): empirical evidence, reconstruction methodology and validation.
- [Submission](notebooks/02_submission.ipynb): conversion of reconstructed returns into binary predictions.

## Discussion and future work

These results illustrate the potential impact of temporal information leakage on benchmark performance rather than prospective forecasting ability.

A natural next step would be to remove overlapping observations that expose earlier targets and reassess forecasting performance under a strictly chronological evaluation framework.

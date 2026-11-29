# What is and is not available

| Item | Status |
|---|---|
| Matched-epoch ResNet-10 check (paper Sec. VI-G): code, per-seed results, per-client logs | **Available, and re-derivable by `reproduce_all.sh`** |
| Fraud / small-CNN follow-up (Appendix, Sec. VI-F): cells and CSVs | Available as run on Kaggle; **not re-run in a clean environment** |
| Main CIFAR-10 ResNet-10 grid (Table IV): training code | **Not available** (lost) |
| Main grid: per-seed accuracies | **Not available**; only the summaries (mean +/- std over 5 seeds) survive |
| Main grid: privacy logs | **Not available**. Per-client sizes were regenerated from the seed (the Dirichlet partition is deterministic) and epsilon was recomputed with Opacus; these are reconstructions, and the paper labels them as such |
| Main grid: privacy guarantee | **Not established** (sampler/accountant mismatch). Fix = re-run under Poisson sampling with per-client noise |
| Docker image | **Not provided / not tested.** No Dockerfile is shipped, on purpose |
| Training cells in a clean environment | The cells were smoke-tested on CPU with synthetic data and run on Kaggle; they were not re-run on another machine |

Do not present reconstructed values as original logs.

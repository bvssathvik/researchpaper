# Privacy-Preserving Data Analytics Using Federated Learning: Non-IID Heterogeneity, Differential Privacy, and Financial Fraud Detection

Code, raw results and logs for the paper by Sathvik Boddupalli (Amrita Vishwa Vidyapeetham, Vijayawada). All files are in one flat folder.

**Read `MISSING_ARTIFACTS.md` first.** Not everything in the paper can be reproduced from this repository, and that file says exactly what.

## Reproduce the matched-epoch numbers now (no GPU, about one minute)
```
pip install -r requirements.txt
python verify_privacy_logs.py
python reproduce_matched_epoch.py
```
(Linux/Mac: `bash reproduce_all.sh` runs both.) The first script recomputes every client's epsilon for all 25 DP runs of the matched-epoch ResNet-10 check from the logged client sizes, noise multipliers, epochs, rounds and batch size (250 client values, all within 0.02% of their targets). The second regenerates the table, all 20 paired contrasts with 95% t-intervals and the figure from the per-seed results, and checks them against the numbers printed in the paper (Section VI-G). Tested in a fresh virtual environment on Python 3.13.

## Files
| File(s) | Content |
|---|---|
| `Revised_Research_Paper_v14.pdf`, `main.tex` | The manuscript |
| `rdp_accountant.py` | RDP accountant for the Poisson-subsampled Gaussian mechanism (matches Opacus: eps=4.6547 for q=0.032, sigma=1.1, 600 steps, delta=1e-5) |
| `verify_privacy_logs.py`, `reproduce_matched_epoch.py`, `expected_values.json`, `reproduce_all.sh`, `requirements.txt` | Reproduction scripts and the paper values they check against |
| `cell1_RESNET_CELL.py`, `cell2_RESNET_FINAL_CELL.py` | The two Kaggle cells behind Section VI-G. `cell2` is self-contained (CIFAR-10 must be attached to the notebook); it ran 3.89 h on a Tesla T4 for 49 runs |
| `TARGETED_CELL.py`, `GAP_RESUME_CELL.py` | Kaggle cells for the fraud / small-CNN follow-up experiments |
| `results_pooled.csv` | Per-seed accuracy for all 66 matched-epoch runs |
| `results_resnet2.csv`, `results_resnet.csv`, `summary_resnet.csv`, `summary_pooled.csv` | Full per-run records (incl. per-client sizes, sigmas, epsilons) and summaries of the two cells. Column meanings in `RAW_DATA_README.md` |
| `records.jsonl`, `kaggle_log_cell2.txt`, `manifest2.json`, `report_resnet2.md` | Complete log and per-run records of the second cell |
| other `*.csv` (T1_..., T6_..., results_..., ALL_runs_raw.csv, STATISTICAL_CONTRASTS.csv) | All other CSVs produced during the study (main-grid summaries, fraud, small CNN, Byzantine, compression) |
| `make_fig1.py` | Script that draws Figure 1 |

## Setting of the matched-epoch check (paper Section VI-G)
ResNet-10 with GroupNorm (4,903,242 parameters), 10 clients, 20 rounds, 10,000-image training subset, full 10,000-image test set, AdamW (lr 1e-3, weight decay 1e-4), batch 32, clip 1.0, delta 1e-5, true Poisson sampling, per-client noise multiplier, no augmentation. Seeds 42-46 (key arms) or 42-44. Hardware: Tesla T4, PyTorch 2.10 + CUDA 12.8.

## What this repository does not establish
The main CIFAR-10 grid (paper Table IV) used shuffled fixed-size batches while its accountant assumed Poisson sampling, so its epsilon=2 is a nominal calibration, not an established guarantee. The matched-epoch check uses a valid sampler/accountant pair but is a reduced setting and does not validate that grid.

## Licence and citation
No licence has been chosen yet. Add one before making the repository public.

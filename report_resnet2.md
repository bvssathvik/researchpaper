# ResNet-10 cell 2: report

- 49 new runs in 3.89 h on Tesla T4; plan had 49. Pooled with the 17 earlier runs.
- ResNet-10 GroupNorm, 4,903,242 parameters; 10 clients; 20 rounds; 10000-image training subset; full 10,000-image test set; AdamW; defaults lr 0.001, batch 32, clip 1.0; delta 1e-05.
- DP: true Poisson sampling, per-client sigma (every client reaches the target eps). Per-client sizes, sigmas and eps are saved per run in results_resnet2.csv.

## Pooled summary
```
alpha                arm  n  acc_mean  acc_std  acc_min  acc_max
  0.1        dp_eps16_E1  3    0.2094   0.0128   0.2010   0.2242
  0.1         dp_eps2_E1  5    0.1846   0.0170   0.1643   0.2043
  0.1         dp_eps2_E2  3    0.1920   0.0229   0.1703   0.2159
  0.1         dp_eps8_E1  3    0.2052   0.0206   0.1871   0.2276
  0.1            nodp_E1  5    0.2617   0.0342   0.2297   0.3092
  0.1            nodp_E2  5    0.3341   0.0405   0.2854   0.3818
  0.1     nodp_E2_topk10  3    0.1104   0.0180   0.1000   0.1312
  0.1  nodp_E2_topk10_ef  3    0.2666   0.0608   0.2069   0.3284
  iid        dp_eps16_E1  3    0.2910   0.0153   0.2758   0.3064
  iid         dp_eps2_E1  5    0.2328   0.0108   0.2203   0.2476
  iid    dp_eps2_E1_B128  1    0.2571      NaN   0.2571   0.2571
  iid    dp_eps2_E1_B256  1    0.2288      NaN   0.2288   0.2288
  iid dp_eps2_E1_clip0.1  1    0.2472      NaN   0.2472   0.2472
  iid   dp_eps2_E1_clip5  1    0.2473      NaN   0.2473   0.2473
  iid  dp_eps2_E1_lr3e-3  1    0.2292      NaN   0.2292   0.2292
  iid  dp_eps2_E1_lr3e-4  1    0.2097      NaN   0.2097   0.2097
  iid         dp_eps2_E2  3    0.2399   0.0047   0.2354   0.2447
  iid         dp_eps8_E1  3    0.2776   0.0136   0.2631   0.2902
  iid            nodp_E1  5    0.4530   0.0110   0.4385   0.4622
  iid            nodp_E2  5    0.5406   0.0060   0.5347   0.5495
  iid     nodp_E2_topk10  3    0.4601   0.0057   0.4538   0.4647
  iid  nodp_E2_topk10_ef  3    0.5022   0.0091   0.4954   0.5126
```

## Contrasts (pp)
```
alpha=iid  EPOCH EFFECT, non-private (E=2 minus E=1)                          per-seed (pp): [8.75, 7.25, 10.45, 9.13, 8.21]  mean +8.76 pp (n=5)  95% t-interval [+7.29, +10.22]
alpha=iid  MATCHED-EPOCH DP COST at eps 2 (no-DP E=1 minus DP E=1)            per-seed (pp): [21.44, 24.19, 19.92, 21.37, 23.18]  mean +22.02 pp (n=5)  95% t-interval [+19.94, +24.10]
alpha=iid  ORIGINAL CONFOUNDED COMPARISON (no-DP E=2 minus DP E=1)            per-seed (pp): [30.19, 31.44, 30.37, 30.5, 31.39]  mean +30.78 pp (n=5)  95% t-interval [+30.04, +31.51]
alpha=iid  TOP-K COST, no error feedback (dense E=2 minus Top-K 10%)          per-seed (pp): [8.76, 7.0, 8.92]  mean +8.23 pp (n=3)  95% t-interval [+5.58, +10.87]
alpha=iid  TOP-K COST, with error feedback (dense E=2 minus Top-K 10% + EF)   per-seed (pp): [3.69, 3.61, 4.76]  mean +4.02 pp (n=3)  95% t-interval [+2.42, +5.62]
alpha=iid  ERROR-FEEDBACK GAIN (Top-K+EF minus Top-K)                         per-seed (pp): [5.07, 3.39, 4.16]  mean +4.21 pp (n=3)  95% t-interval [+2.12, +6.30]
alpha=iid  GAIN FROM LARGER BUDGET (DP eps 8 minus eps 2, E=1)                per-seed (pp): [4.26, 4.28, 4.01]  mean +4.18 pp (n=3)  95% t-interval [+3.81, +4.56]
alpha=iid  GAIN FROM LARGER BUDGET (DP eps 16 minus eps 2, E=1)               per-seed (pp): [5.88, 5.55, 5.14]  mean +5.52 pp (n=3)  95% t-interval [+4.60, +6.44]
alpha=iid  DP COST AT eps 16 (no-DP E=1 minus DP E=1)                         per-seed (pp): [15.56, 18.64, 14.78]  mean +16.33 pp (n=3)  95% t-interval [+11.26, +21.40]
alpha=iid  MATCHED-EPOCH DP COST at eps 2 (no-DP E=2 minus DP E=2)            per-seed (pp): [30.48, 29.93, 30.35]  mean +30.25 pp (n=3)  95% t-interval [+29.54, +30.97]
alpha=0.1  EPOCH EFFECT, non-private (E=2 minus E=1)                          per-seed (pp): [7.98, 5.57, 5.76, 9.64, 7.26]  mean +7.24 pp (n=5)  95% t-interval [+5.16, +9.33]
alpha=0.1  MATCHED-EPOCH DP COST at eps 2 (no-DP E=1 minus DP E=1)            per-seed (pp): [8.64, 2.54, 6.38, 7.35, 13.63]  mean +7.71 pp (n=5)  95% t-interval [+2.72, +12.70]
alpha=0.1  ORIGINAL CONFOUNDED COMPARISON (no-DP E=2 minus DP E=1)            per-seed (pp): [16.62, 8.11, 12.14, 16.99, 20.89]  mean +14.95 pp (n=5)  95% t-interval [+8.84, +21.06]
alpha=0.1  TOP-K COST, no error feedback (dense E=2 minus Top-K 10%)          per-seed (pp): [23.43, 18.54, 20.34]  mean +20.77 pp (n=3)  95% t-interval [+14.63, +26.91]
alpha=0.1  TOP-K COST, with error feedback (dense E=2 minus Top-K 10% + EF)   per-seed (pp): [3.71, 7.85, 3.91]  mean +5.16 pp (n=3)  95% t-interval [-0.64, +10.96]
alpha=0.1  ERROR-FEEDBACK GAIN (Top-K+EF minus Top-K)                         per-seed (pp): [19.72, 10.69, 16.43]  mean +15.61 pp (n=3)  95% t-interval [+4.26, +26.97]
alpha=0.1  GAIN FROM LARGER BUDGET (DP eps 8 minus eps 2, E=1)                per-seed (pp): [2.83, -0.34, 0.5]  mean +1.00 pp (n=3)  95% t-interval [-3.08, +5.08]
alpha=0.1  GAIN FROM LARGER BUDGET (DP eps 16 minus eps 2, E=1)               per-seed (pp): [2.49, -0.12, 1.89]  mean +1.42 pp (n=3)  95% t-interval [-1.98, +4.82]
alpha=0.1  DP COST AT eps 16 (no-DP E=1 minus DP E=1)                         per-seed (pp): [6.15, 2.66, 4.49]  mean +4.43 pp (n=3)  95% t-interval [+0.10, +8.77]
alpha=0.1  MATCHED-EPOCH DP COST at eps 2 (no-DP E=2 minus DP E=2)            per-seed (pp): [14.96, 9.56, 13.32]  mean +12.61 pp (n=3)  95% t-interval [+5.74, +19.49]
SWEEP alpha=iid  dp_eps2_E1_clip0.1     acc 24.72%  (reference dp_eps2_E1 seed 42: 24.76%)
SWEEP alpha=iid  dp_eps2_E1_clip5       acc 24.73%  (reference dp_eps2_E1 seed 42: 24.76%)
SWEEP alpha=iid  dp_eps2_E1_lr3e-4      acc 20.97%  (reference dp_eps2_E1 seed 42: 24.76%)
SWEEP alpha=iid  dp_eps2_E1_lr3e-3      acc 22.92%  (reference dp_eps2_E1 seed 42: 24.76%)
SWEEP alpha=iid  dp_eps2_E1_B128        acc 25.71%  (reference dp_eps2_E1 seed 42: 24.76%)
SWEEP alpha=iid  dp_eps2_E1_B256        acc 22.88%  (reference dp_eps2_E1 seed 42: 24.76%)
```
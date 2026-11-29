"""Independently recompute every client's epsilon for every DP run of the matched-epoch ResNet-10 check from the LOGGED
client sizes, noise multipliers, local epochs, rounds and batch size (true Poisson sampling, q = B/n, steps = rounds*E*ceil(n/B)).
Logged sigmas are rounded to 4 decimals, so a small relative deviation is expected; we require < 1 percent."""
import sys, json, math, os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rdp_accountant import epsilon_of
df = pd.read_csv(os.path.join(HERE, "results_resnet2.csv"))
dp = df[df["mode"] == "dp"]; worst = 0.0; n = 0
for r in dp.itertuples():
    sizes = json.loads(r.client_sizes); sig = json.loads(r.client_sigmas)
    for nk, s in zip(sizes, sig):
        B = min(int(r.B), nk); q = B / nk; T = int(r.rounds) * int(r.E) * math.ceil(nk / B)
        e = epsilon_of(q, s, T); worst = max(worst, abs(e - r.eps_target) / r.eps_target); n += 1
print(f"DP runs: {len(dp)}  client checks: {n}  worst relative deviation from target eps: {worst:.4%}")
ok = worst < 0.01
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)

"""Regenerate Table (VI-G), all paired contrasts and the figure from the released per-seed results, and check them against the
values printed in the paper. Usage: python reproduce_matched_epoch.py"""
import os, sys, json
import numpy as np, pandas as pd, scipy.stats as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = HERE
d = pd.read_csv(os.path.join(ROOT, "results_pooled.csv")); d["acc"] *= 100; d["alpha"] = d.alpha.astype(str)
g = lambda a, ar: d[(d.alpha == a) & (d.arm == ar)].sort_values("seed").set_index("seed").acc
ARMS = ["nodp_E1", "nodp_E2", "dp_eps2_E1", "dp_eps2_E2", "dp_eps8_E1", "dp_eps16_E1", "nodp_E2_topk10", "nodp_E2_topk10_ef"]
rows = [dict(alpha=a, arm=ar, n=len(g(a, ar)), mean=g(a, ar).mean(), std=g(a, ar).std(ddof=1)) for a in ["iid", "0.1"] for ar in ARMS]
tab = pd.DataFrame(rows); tab.to_csv(os.path.join(ROOT, "table_matched_epoch.csv"), index=False)
CONTR = [("epoch effect (E2-E1, no-DP)", "nodp_E2", "nodp_E1"), ("matched DP cost eps2 (noDP E1 - DP E1)", "nodp_E1", "dp_eps2_E1"),
         ("original confounded (noDP E2 - DP E1)", "nodp_E2", "dp_eps2_E1"), ("matched DP cost eps2, E2", "nodp_E2", "dp_eps2_E2"),
         ("gain eps8 vs eps2", "dp_eps8_E1", "dp_eps2_E1"), ("gain eps16 vs eps2", "dp_eps16_E1", "dp_eps2_E1"),
         ("DP cost at eps16", "nodp_E1", "dp_eps16_E1"), ("Top-K cost (no EF)", "nodp_E2", "nodp_E2_topk10"),
         ("Top-K cost (with EF)", "nodp_E2", "nodp_E2_topk10_ef"), ("EF gain", "nodp_E2_topk10_ef", "nodp_E2_topk10")]
cr = []
for a in ["iid", "0.1"]:
    for name, x, y in CONTR:
        dd = (g(a, x) - g(a, y)).dropna(); n = len(dd); m = dd.mean(); h = st.t.ppf(.975, n - 1) * dd.std(ddof=1) / np.sqrt(n)
        cr.append(dict(alpha=a, contrast=name, n=n, mean_pp=m, lo=m - h, hi=m + h, per_seed=list(dd.round(2))))
cr = pd.DataFrame(cr); cr.to_csv(os.path.join(ROOT, "contrasts_matched_epoch.csv"), index=False)
print(tab.round(2).to_string(index=False)); print(cr.round(2).to_string(index=False))
# figure
lab = ["No-DP E=1", "No-DP E=2", "DP eps=2 E=1", "DP eps=2 E=2", "DP eps=8 E=1", "DP eps=16 E=1", "Top-K 10% (E=2)", "Top-K+EF (E=2)"]
col = ["#0072B2", "#56B4E9", "#D55E00", "#CC79A7", "#E69F00", "#F0E442", "#999999", "#009E73"]
fig, ax = plt.subplots(figsize=(3.5, 2.7)); plt.rcParams.update({"font.size": 7})
for gi, a in enumerate(["iid", "0.1"]):
    for i, (ar, c) in enumerate(zip(ARMS, col)):
        s = g(a, ar); x = gi * 10 + i
        ax.bar(x, s.mean(), color=c, label=lab[i] if gi == 0 else None, width=0.85); ax.scatter([x] * len(s), s, color="k", s=4, zorder=3)
ax.axhline(10, ls=":", color="gray"); ax.set_xticks([3.5, 13.5]); ax.set_xticklabels(["IID", "alpha=0.1"]); ax.set_ylabel("test accuracy (%)"); ax.set_ylim(0, 75)
ax.legend(fontsize=5, ncol=2, frameon=False, loc="upper right"); plt.tight_layout(); plt.savefig(os.path.join(ROOT, "f6_resnet_fix.pdf"))
# check against the numbers printed in the paper
exp = json.load(open(os.path.join(HERE, "expected_values.json"))); bad = 0
for k, v in exp.items():
    a, name = k.split("|"); got = cr[(cr.alpha == a) & (cr.contrast == name)].mean_pp.iloc[0]
    if abs(got - v) > 0.006: print("MISMATCH", k, got, v); bad += 1
for k, v in exp.get("_means", {}).items(): pass
print("PAPER CHECK:", "PASS" if bad == 0 else f"FAIL ({bad})"); sys.exit(1 if bad else 0)

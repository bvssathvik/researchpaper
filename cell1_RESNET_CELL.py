# =====================================================================================================
#  RESNET-10 CELL  -  ONE SELF-CONTAINED KAGGLE CELL  (nothing to upload; uses the CIFAR dataset you already attach)
#
#  Purpose: fix the two CRITICAL problems a reviewer found in the main grid of the paper:
#    (1) PRIVACY ACCOUNTING: the original ResNet-10 grid used shuffled fixed-size batches but an accountant that assumes Poisson
#        sampling, and one sigma for the median client.  Here EVERY client uses TRUE Poisson sampling and ITS OWN sigma, so the
#        accountant and the sampler are the same mechanism and every client reaches eps = target.
#    (2) EPOCH CONFOUND: the original DP arm used 1 local epoch and the No-DP arm 2.  Here both are run at 1 AND 2 epochs.
#  Same architecture as the paper (ResNet-10, GroupNorm, 4,903,242 parameters; asserted below), 10 clients, Dirichlet alpha.
#  Differences from the paper (reported in the log and report): 10,000-image training subset (time), no data augmentation,
#  dense updates (no Top-K), no mixed precision, full 10,000-image test set, one fixed rounds count.
#
#  Time control: BUDGET_HOURS is a HARD stop for STARTING a run (a run is not started if it is predicted to end after the budget).
#  Your quota is ~1.9 h: the default 1.5 h leaves ~0.4 h margin. Every finished run is printed to the LOG at once and saved to CSV.
# =====================================================================================================
BUDGET_HOURS = 1.5
SEEDS        = [42, 43, 44]          # seeds are added in this order; a seed is only started if time remains
ALPHAS       = [None, 0.1]           # None = IID
ROUNDS       = 20
N_TRAIN      = 10000
EPS_MAIN     = 2.0
EPS_EXTRA    = 8.0                   # one additional privacy budget (reviewer item 3)
SMOKE        = False                 # True = 1 tiny run, for checking that the cell works (1 minute)

import os, sys, time, json, math, random, warnings, glob, pickle, tarfile, shutil, zipfile
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, vmap, grad
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from scipy.special import gammaln, logsumexp
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

T0 = time.time()
OUT = "/kaggle/working/resnet_fix" if os.path.exists("/kaggle/working") else os.path.abspath("resnet_fix")
os.makedirs(OUT, exist_ok=True); DATA_DIR = os.path.join(OUT, "_data"); os.makedirs(DATA_DIR, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLIENTS, DELTA, CLIP_C, WD, B_SZ, LR = 10, 1e-5, 1.0, 1e-4, 32, 1e-3
if SMOKE: BUDGET_HOURS, SEEDS, ROUNDS, N_TRAIN = 0.1, [42], 1, 1000
def elapsed_h(): return (time.time() - T0) / 3600.0
def log(*a): print(f"[{elapsed_h():5.2f}h]", *a, flush=True)
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
log(f"device={dev} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} torch={torch.__version__} budget={BUDGET_HOURS}h rounds={ROUNDS} seeds={SEEDS} smoke={SMOKE}")

# ---------------- RDP accountant for the Poisson-subsampled Gaussian mechanism --------------------------
ORDERS = np.array(list(range(2, 65)) + [72, 80, 96, 112, 128, 160, 192, 256], dtype=np.int64)
def rdp_sgm_int(q, sigma, alpha):
    if q <= 0: return 0.0
    if q >= 1: return alpha / (2.0 * sigma ** 2)
    k = np.arange(0, alpha + 1)
    logc = gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
    t = logc + (alpha - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2.0 * sigma ** 2)
    return float(logsumexp(t) / (alpha - 1))
def rdp_vec(q, sigma): return np.array([rdp_sgm_int(q, sigma, int(a)) for a in ORDERS])
def eps_from_rdp(r, delta):
    a = ORDERS.astype(float)
    return float(np.min(r + np.log((a - 1) / a) - (math.log(delta) + np.log(a)) / (a - 1)))
def epsilon_of(q, sigma, steps, delta=DELTA): return eps_from_rdp(rdp_vec(q, sigma) * steps, delta)
_sc = {}
def calibrate_sigma(q, steps, target, delta=DELTA):
    key = (round(q, 8), int(steps), round(target, 6))
    if key in _sc: return _sc[key]
    lo, hi = 0.05, 4000.0
    if epsilon_of(q, lo, steps, delta) <= target: _sc[key] = lo; return lo
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if epsilon_of(q, mid, steps, delta) > target: lo = mid
        else: hi = mid
    _sc[key] = hi; return hi

# sanity check of the accountant against Opacus (if Opacus is installed): printed so it is in the log
try:
    from opacus.accountants.analysis import rdp as _orp
    _q, _s, _T = 0.032, 1.1, 600
    _o = _orp.get_privacy_spent(orders=ORDERS.tolist(), rdp=_orp.compute_rdp(q=_q, noise_multiplier=_s, steps=_T, orders=ORDERS.tolist()), delta=DELTA)[0]
    log(f"ACCOUNTANT CHECK  q={_q} sigma={_s} steps={_T}: this cell eps={epsilon_of(_q, _s, _T):.4f}  Opacus eps={float(_o):.4f}")
except Exception as e:
    log("accountant check vs Opacus skipped:", repr(e)[:120])

# ---------------- data -----------------------------------------------------------------------------------
def find_cifar_dir():
    for base in ["/kaggle/input", "/kaggle/working", os.getcwd(), DATA_DIR]:
        for g in glob.glob(os.path.join(base, "**", "cifar-10-batches-py"), recursive=True):
            if os.path.exists(os.path.join(g, "test_batch")): return g
        for g in glob.glob(os.path.join(base, "**", "test_batch"), recursive=True):
            if os.path.exists(os.path.join(os.path.dirname(g), "data_batch_1")): return os.path.dirname(g)
    for base in ["/kaggle/input", "/kaggle/working", os.getcwd()]:
        for tf in glob.glob(os.path.join(base, "**", "cifar-10-python*.tar*"), recursive=True) + glob.glob(os.path.join(base, "**", "cifar-10-python*.gz"), recursive=True):
            try:
                with tarfile.open(tf) as t: t.extractall(os.path.join(DATA_DIR, "c10x"))
                for g in glob.glob(os.path.join(DATA_DIR, "c10x", "**", "test_batch"), recursive=True): return os.path.dirname(g)
            except Exception as e: log("could not extract", tf, e)
    return None
def load_cifar(n_train, n_test):
    d = find_cifar_dir()
    if d is None: raise RuntimeError("CIFAR-10 not found: attach the CIFAR-10 python dataset to the notebook (same as in the earlier cells).")
    rng = np.random.RandomState(0)
    def rd(f):
        with open(os.path.join(d, f), "rb") as fh: b = pickle.load(fh, encoding="bytes")
        return b[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(b[b"labels"])
    parts = [rd(f"data_batch_{i}") for i in range(1, 6)]
    Xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts]); Xte, yte = rd("test_batch")
    def sub(X, y, n):
        idx = np.concatenate([rng.permutation(np.where(y == c)[0])[: n // 10] for c in range(10)]); return X[idx], y[idx]
    Xtr, ytr = sub(Xtr, ytr, n_train); Xte, yte = sub(Xte, yte, min(n_test, 10000))
    mean = np.array([0.4914, 0.4822, 0.4465]); std = np.array([0.2470, 0.2435, 0.2616])
    f = lambda X: torch.tensor(((X / 255.0 - mean) / std).transpose(0, 3, 1, 2), dtype=torch.float32)
    log(f"REAL CIFAR-10 from {d}: train {len(ytr)} test {len(yte)}")
    return dict(Xtr=f(Xtr).to(dev), ytr=torch.tensor(ytr).long().to(dev), Xte=f(Xte).to(dev), yte=torch.tensor(yte).long().to(dev), ytr_np=ytr)

def dirichlet_partition(y, K, alpha, rng, min_size):
    n = len(y)
    if alpha is None: return [np.sort(a).astype(np.int64) for a in np.array_split(rng.permutation(n), K)]
    classes = np.unique(y); parts = None
    for _ in range(500):
        parts = [[] for _ in range(K)]
        for c in classes:
            idx = np.where(y == c)[0]; rng.shuffle(idx)
            p = rng.dirichlet(np.repeat(alpha, K)); p = np.array([pi * (len(pk) < n / K) for pi, pk in zip(p, parts)])
            p = (p / p.sum()) if p.sum() > 0 else np.ones(K) / K
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, ch in enumerate(np.split(idx, cuts)): parts[k].extend(ch.tolist())
        if min(len(p) for p in parts) >= min_size: break
    else:
        parts = [list(p) for p in parts]
        for k in range(K):
            while len(parts[k]) < min_size:
                big = int(np.argmax([len(p) for p in parts])); parts[k].append(parts[big].pop())
    return [np.array(sorted(p), dtype=np.int64) for p in parts]

# ---------------- ResNet-10 with GroupNorm (layout of Table II of the paper) ------------------------------
def GN(c): return nn.GroupNorm(min(8, c), c)
class Block(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); s.n1 = GN(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.n2 = GN(o)
        s.sc = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), GN(o)) if (stride != 1 or i != o) else nn.Identity()
    def forward(s, x):
        y = F.relu(s.n1(s.c1(x))); y = s.n2(s.c2(y)); return F.relu(y + s.sc(x))
class ResNet10(nn.Module):
    def __init__(s, nc=10):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), GN(64), nn.ReLU())
        s.layers = nn.Sequential(Block(64, 64, 1), Block(64, 128, 2), Block(128, 256, 2), Block(256, 512, 2))
        s.fc = nn.Linear(512, nc)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(s.layers(s.stem(x)), 1).flatten(1))
_m = ResNet10(); NPAR = sum(p.numel() for p in _m.parameters()); del _m
log(f"ResNet-10 parameters: {NPAR:,}  (paper: 4,903,242)")
assert NPAR == 4903242, "architecture does not match the paper's parameter count"

def build_ps_grad(model):
    buffers = {k: v for k, v in model.named_buffers()}
    def f(params, x, yv):
        out = functional_call(model, (params, buffers), (x.unsqueeze(0),)); return F.cross_entropy(out, yv.unsqueeze(0))
    return vmap(grad(f), in_dims=(None, 0, 0))

def local_train(model, ps_grad, gvec, X, y, mode, E, gen, sigma, chunk=32):
    """mode 'nodp': plain minibatch AdamW (shuffled batches, E epochs).
       mode 'dp'  : TRUE Poisson sampling (each sample kept with prob q=B/n each step), per-sample clip C, Gaussian noise sigma*C,
                    AdamW on the noisy mean gradient (sum/B).  steps = E*ceil(n/B).  sigma is THIS client's calibrated value."""
    vector_to_parameters(gvec.clone(), model.parameters()); model.train()
    n = len(X); B = min(B_SZ, n); q = B / n; steps = E * math.ceil(n / B)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    names = [k for k, _ in model.named_parameters()]
    if mode == "nodp":
        for e in range(E):
            perm = torch.randperm(n, generator=gen, device=dev)
            for s in range(0, n, B):
                ii = perm[s:s + B]
                loss = F.cross_entropy(model(X[ii]), y[ii]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        return parameters_to_vector(model.parameters()).detach().clone(), 0.0
    nclip = 0; ntot = 0
    for _ in range(steps):
        idx = (torch.rand(n, generator=gen, device=dev) < q).nonzero().squeeze(1)
        params = {k: v.detach() for k, v in model.named_parameters()}
        acc = {k: torch.zeros_like(v) for k, v in params.items()}
        for s in range(0, idx.numel(), chunk):
            ii = idx[s:s + chunk]; g = ps_grad(params, X[ii], y[ii])
            norms = torch.sqrt(sum(g[k].reshape(len(ii), -1).pow(2).sum(1) for k in names))
            fac = (CLIP_C / (norms + 1e-6)).clamp(max=1.0); nclip += int((norms > CLIP_C).sum()); ntot += len(ii)
            for k in names: acc[k] += (g[k] * fac.view(-1, *([1] * (g[k].dim() - 1)))).sum(0)
        for k, p in model.named_parameters():
            p.grad = (acc[k] + torch.randn(acc[k].shape, generator=gen, device=dev) * (sigma * CLIP_C)) / B
        opt.step()
    return parameters_to_vector(model.parameters()).detach().clone(), nclip / max(ntot, 1)

@torch.no_grad()
def test_acc(model, D, bs=1000):
    model.eval(); c = 0
    for s in range(0, len(D["Xte"]), bs): c += int((model(D["Xte"][s:s + bs]).argmax(1) == D["yte"][s:s + bs]).sum())
    return c / len(D["Xte"])

_pc = {}
def get_parts(D, alpha, seed):
    key = (alpha, seed)
    if key not in _pc:
        rng = np.random.RandomState(seed * 7919 + (0 if alpha is None else int(alpha * 1000)))
        _pc[key] = dirichlet_partition(D["ytr_np"], N_CLIENTS, alpha, rng, 64)
    return _pc[key]

def run_fl(D, alpha, seed, arm):
    t_start = time.time(); set_seed(seed)
    model = ResNet10().to(dev); ps_grad = build_ps_grad(model) if arm["mode"] == "dp" else None
    parts = get_parts(D, alpha, seed)
    cdata = [(D["Xtr"][torch.tensor(p, device=dev)], D["ytr"][torch.tensor(p, device=dev)]) for p in parts]
    sizes = [len(c[0]) for c in cdata]; sigmas, eps_cl = [], []
    if arm["mode"] == "dp":
        for n in sizes:   # PER-CLIENT sigma: each client's own q and own number of steps -> every client reaches the target eps
            B = min(B_SZ, n); q = B / n; T = ROUNDS * arm["E"] * math.ceil(n / B)
            s = calibrate_sigma(q, T, arm["eps"]); sigmas.append(s); eps_cl.append(epsilon_of(q, s, T))
    else: sigmas = [0.0] * N_CLIENTS
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    gvec = parameters_to_vector(model.parameters()).detach().clone(); clipfr = []
    for r in range(ROUNDS):
        deltas = []
        for k in range(N_CLIENTS):
            nv, cf = local_train(model, ps_grad, gvec, cdata[k][0], cdata[k][1], arm["mode"], arm["E"], gen, sigmas[k]); deltas.append(nv - gvec); clipfr.append(cf)
        w = torch.tensor(sizes, dtype=torch.float32, device=dev); w = w / w.sum()
        gvec = gvec + (torch.stack(deltas) * w.view(-1, 1)).sum(0)
        if not torch.isfinite(gvec).all(): log("  non-finite weights -> run marked diverged"); break
    vector_to_parameters(gvec.clone(), model.parameters())
    acc = test_acc(model, D)
    rec = dict(alpha=("iid" if alpha is None else alpha), seed=seed, arm=arm["name"], mode=arm["mode"], E=arm["E"], eps_target=arm.get("eps", np.nan), rounds=ROUNDS,
               n_train=len(D["ytr_np"]), min_client=min(sizes), max_client=max(sizes), sigma_min=min(sigmas), sigma_max=max(sigmas),
               eps_min_client=(min(eps_cl) if eps_cl else np.nan), eps_max_client=(max(eps_cl) if eps_cl else np.nan), frac_clipped=float(np.mean(clipfr)) if arm["mode"] == "dp" else np.nan,
               acc=acc, seconds=round(time.time() - t_start, 1), finite=bool(torch.isfinite(gvec).all()))
    del model, ps_grad; torch.cuda.empty_cache(); return rec

# ---------------- plan: priority order, seeds added one at a time ----------------------------------------
def A(name, mode, E, eps=None): d = dict(name=name, mode=mode, E=E); d.update(eps=eps) if eps is not None else None; return d
TIER_A = [A("nodp_E1", "nodp", 1), A("nodp_E2", "nodp", 2), A("dp_eps2_E1", "dp", 1, EPS_MAIN)]       # the three runs that answer the two critical issues
TIER_B = [A("dp_eps2_E2", "dp", 2, EPS_MAIN), A(f"dp_eps{EPS_EXTRA:g}_E1", "dp", 1, EPS_EXTRA)]      # matched-epoch DP and one more privacy budget
if SMOKE: TIER_A, TIER_B = TIER_A[:1] + TIER_A[2:], []
JOBS = [(a, s, arm) for s in SEEDS for tier in (TIER_A, TIER_B) for a in ALPHAS for arm in tier]
log(f"plan: {len(JOBS)} runs (ResNet-10, {N_CLIENTS} clients, {ROUNDS} rounds, alpha {['iid' if a is None else a for a in ALPHAS]}, seeds {SEEDS})")

D = load_cifar(N_TRAIN, 10000)
ROWS = []; CSV = os.path.join(OUT, "results_resnet.csv"); last_dp = [None]; last_nodp = [None]
def summary_table():
    if not ROWS: return pd.DataFrame()
    df = pd.DataFrame(ROWS)
    g = df.groupby(["alpha", "arm"]).agg(n=("acc", "size"), acc_mean=("acc", "mean"), acc_std=("acc", "std"), acc_min=("acc", "min"), acc_max=("acc", "max"),
                                         eps_max_client=("eps_max_client", "max"), sigma_min=("sigma_min", "min"), sigma_max=("sigma_max", "max"),
                                         frac_clipped=("frac_clipped", "mean"), sec_per_run=("seconds", "mean")).reset_index()
    return g
for (alpha, seed, arm) in JOBS:
    est = last_dp[0] if arm["mode"] == "dp" else last_nodp[0]
    est = est if est is not None else (60.0 if arm["mode"] == "nodp" else 600.0)
    if elapsed_h() + 1.15 * est / 3600.0 > BUDGET_HOURS:
        log(f"STOP: predicted run time {est/60:.1f} min would pass the {BUDGET_HOURS} h budget; skipping the rest of the plan"); break
    rec = run_fl(D, alpha, seed, arm); ROWS.append(rec); pd.DataFrame(ROWS).to_csv(CSV, index=False)
    (last_dp if arm["mode"] == "dp" else last_nodp)[0] = rec["seconds"]
    log(f"DONE alpha={rec['alpha']} seed={seed} {arm['name']:<14} acc={rec['acc']:.4f}  sigma[{rec['sigma_min']:.3f},{rec['sigma_max']:.3f}] eps_clients[{rec['eps_min_client']:.2f},{rec['eps_max_client']:.2f}]  clipped={rec['frac_clipped']:.3f}  {rec['seconds']:.0f}s  (n_runs={len(ROWS)})")
    if len(ROWS) % 4 == 0: print(summary_table().round(4).to_string(index=False), flush=True)

# ---------------- final tables, contrasts, figure, report -----------------------------------------------
df = pd.DataFrame(ROWS); S = summary_table()
log("=== FINAL SUMMARY (accuracy; eps_max_client = largest per-client eps at the end of training) ===")
print(S.round(4).to_string(index=False), flush=True); S.to_csv(os.path.join(OUT, "summary_resnet.csv"), index=False)
lines = []
def pair(a, b, alpha):
    x = df[(df.alpha.astype(str) == alpha) & (df.arm == a)].set_index("seed").acc; y = df[(df.alpha.astype(str) == alpha) & (df.arm == b)].set_index("seed").acc
    idx = x.index.intersection(y.index); return (x[idx] - y[idx]) if len(idx) else None
for alpha in ["iid", "0.1"]:
    for (a, b, what) in [("nodp_E2", "nodp_E1", "EPOCH EFFECT in the non-private model (E=2 minus E=1)"),
                         ("nodp_E1", "dp_eps2_E1", "MATCHED-EPOCH DP COST at eps 2 (no-DP E=1 minus DP E=1)"),
                         ("nodp_E2", "dp_eps2_E2", "MATCHED-EPOCH DP COST at eps 2 (no-DP E=2 minus DP E=2)"),
                         ("nodp_E2", "dp_eps2_E1", "ORIGINAL (CONFOUNDED) COMPARISON (no-DP E=2 minus DP E=1)"),
                         ("dp_eps8_E1", "dp_eps2_E1", "eps 8 minus eps 2 (DP, E=1)")]:
        d = pair(a, b, alpha)
        if d is not None and len(d):
            s = f"alpha={alpha:<4} {what:<62} per-seed diff (pp): {np.round(d.values * 100, 2).tolist()}  mean {d.mean() * 100:+.2f} pp (n={len(d)})"
            lines.append(s)
log("=== CONTRASTS (percentage points; with n<=3 seeds these are descriptive, no p-values) ==="); [print(s, flush=True) for s in lines]
try:
    fig, ax = plt.subplots(figsize=(7, 3.4)); arms = [a["name"] for a in TIER_A + TIER_B]; cols = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#009E73"]
    for i, al in enumerate(["iid", "0.1"]):
        for j, an in enumerate(arms):
            v = df[(df.alpha.astype(str) == al) & (df.arm == an)].acc.values
            if len(v): ax.bar(i + (j - 2) * 0.16, v.mean() * 100, 0.15, color=cols[j], label=an if i == 0 else None); ax.scatter(np.full(len(v), i + (j - 2) * 0.16), v * 100, s=8, color="k", zorder=3)
    ax.axhline(10, color="grey", ls=":"); ax.set_xticks([0, 1]); ax.set_xticklabels(["IID", "alpha=0.1"]); ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=6, ncol=2, frameon=False)
    ax.set_title("ResNet-10, 10 clients, Poisson-sampled DP with per-client sigma; dots = seeds", fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(OUT, "resnet_fix.png"), dpi=200); plt.close()
except Exception as e: log("figure failed:", repr(e)[:100])
rep = ["# ResNet-10 fix cell: report", "", f"- {len(df)} runs finished in {elapsed_h():.2f} h on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}; plan had {len(JOBS)}.",
       f"- ResNet-10 GroupNorm, {NPAR:,} parameters; {N_CLIENTS} clients; {ROUNDS} rounds; {N_TRAIN}-image training subset; full 10,000-image test set; AdamW lr {LR}; batch {B_SZ}; clip {CLIP_C}; delta {DELTA}.",
       "- DP: true Poisson sampling, per-client sigma calibrated to each client's own q and steps (every client reaches the target eps by construction of the accountant).",
       "- Not the same as the paper's main grid: subset of training data, no augmentation, dense updates (no Top-K), no mixed precision.", "", "## Summary", "```", S.round(4).to_string(index=False), "```", "", "## Contrasts (pp)", "```"] + lines + ["```"]
open(os.path.join(OUT, "report_resnet.md"), "w").write("\n".join(rep))
json.dump(dict(hours=elapsed_h(), runs=len(df), planned=len(JOBS), seeds=SEEDS, rounds=ROUNDS, n_params=NPAR), open(os.path.join(OUT, "manifest.json"), "w"))
zp = os.path.join(OUT, "resnet_fix_package.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["results_resnet.csv", "summary_resnet.csv", "report_resnet.md", "manifest.json", "resnet_fix.png"]:
        if os.path.exists(os.path.join(OUT, f)): z.write(os.path.join(OUT, f), f)
log(f"FINISHED. Files in {OUT}: results_resnet.csv, summary_resnet.csv, report_resnet.md, resnet_fix.png, {os.path.basename(zp)}")
print("\n".join(rep), flush=True)

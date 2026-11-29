# =====================================================================================================
#  RESNET-10 FINAL CELL  -  ONE SELF-CONTAINED KAGGLE CELL (nothing to upload; the CIFAR-10 dataset must be ATTACHED to the notebook,
#  exactly as in the earlier cells; if internet is on and CIFAR is not found it tries to download it).
#  Everything (code, your 17 earlier results, tables, figure, report) is inside this cell.
#
#  What it runs, in priority order (the cell stops by itself before BUDGET_HOURS; every finished run is saved at once):
#   BLOCK 1  seeds 44,45,46 for the key arms (no-DP E=1, no-DP E=2, DP eps=2 E=1) at IID and alpha=0.1  -> 5 seeds per key cell
#   BLOCK 2  DP at LARGER eps (8 and 16), E=1, 3 seeds, IID and alpha=0.1                               -> is accuracy above the floor?
#   BLOCK 3  clip-norm / learning-rate / batch-size sweep at eps=2 (IID, seed 42)                       -> does the floor depend on them?
#   BLOCK 4  dense vs Top-K 10% (with and without error feedback), no-DP E=2, seeds 42,43,44            -> isolates sparsification
#   BLOCK 5  remaining DP eps=2 E=2 cells (completes the matched-epoch grid)
#  DP = TRUE Poisson sampling + PER-CLIENT sigma, so every client reaches its target eps (accountant == sampler).
#  Same ResNet-10 (GroupNorm, 4,903,242 parameters, asserted). Reduced setting vs the paper: 10,000-image training subset, 20 rounds,
#  no augmentation, dense updates (except block 4), no mixed precision, full 10,000-image test set.
# =====================================================================================================
BUDGET_HOURS = 4.0                   # hard stop for STARTING a run (a run is not started if it is predicted to end after this). Quota ~5 h/week: 4.0 leaves a margin. Lower it if you have less left.
SEEDS_NEW    = [44, 45, 46]          # BLOCK 1: new seeds for the key arms (seeds 42, 43 are embedded below from your first run)
EPS_SEEDS    = [42, 43, 44]          # BLOCK 2: seeds for eps 8 / 16 (seed 42 at eps 8 is already in PRIOR)
TOPK_SEEDS   = [42, 43, 44]          # BLOCK 4: dense vs Top-K seeds
SWEEP_SEED   = 42                    # BLOCK 3: clip / learning-rate / batch-size sweep (IID only, one seed)
ALPHAS       = [None, 0.1]           # None = IID
ROUNDS       = 20
N_TRAIN      = 10000
EPS_MAIN     = 2.0
SMOKE        = False                 # True = 3 tiny runs to check the cell works (a few minutes on CPU)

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
if SMOKE: BUDGET_HOURS, SEEDS_NEW, EPS_SEEDS, TOPK_SEEDS, ROUNDS, N_TRAIN = 0.6, [44], [44], [44], 1, 1000
def elapsed_h(): return (time.time() - T0) / 3600.0
def log(*a): print(f"[{elapsed_h():5.2f}h]", *a, flush=True)
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
log(f"device={dev} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} torch={torch.__version__} budget={BUDGET_HOURS}h rounds={ROUNDS} new_seeds={SEEDS_NEW} smoke={SMOKE}")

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
    try:   # last resort: download (works only if the notebook has internet access)
        import urllib.request
        tgz = os.path.join(DATA_DIR, "cifar-10-python.tar.gz"); urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        with tarfile.open(tgz) as t: t.extractall(os.path.join(DATA_DIR, "c10x"))
        for g in glob.glob(os.path.join(DATA_DIR, "c10x", "**", "test_batch"), recursive=True): return os.path.dirname(g)
    except Exception as e: log("CIFAR download failed:", repr(e)[:80])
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

def local_train(model, ps_grad, gvec, X, y, mode, E, gen, sigma, hp, chunk=32):
    """mode 'nodp': plain minibatch AdamW (shuffled batches, E epochs).
       mode 'dp'  : TRUE Poisson sampling (each sample kept with prob q=B/n each step), per-sample clip C, Gaussian noise sigma*C,
                    AdamW on the noisy mean gradient (sum/B).  steps = E*ceil(n/B).  sigma is THIS client's calibrated value."""
    vector_to_parameters(gvec.clone(), model.parameters()); model.train()
    n = len(X); B = min(hp['B'], n); q = B / n; steps = E * math.ceil(n / B)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=WD)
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
            fac = (hp['clip'] / (norms + 1e-6)).clamp(max=1.0); nclip += int((norms > hp['clip']).sum()); ntot += len(ii)
            for k in names: acc[k] += (g[k] * fac.view(-1, *([1] * (g[k].dim() - 1)))).sum(0)
        for k, p in model.named_parameters():
            p.grad = (acc[k] + torch.randn(acc[k].shape, generator=gen, device=dev) * (sigma * hp['clip'])) / B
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
    hp = dict(lr=arm.get('lr', LR), clip=arm.get('clip', CLIP_C), B=arm.get('B', B_SZ)); resid = [None] * N_CLIENTS; kk = None
    if arm["mode"] == "dp":
        for n in sizes:   # PER-CLIENT sigma: each client's own q and own number of steps -> every client reaches the target eps
            B = min(hp['B'], n); q = B / n; T = ROUNDS * arm["E"] * math.ceil(n / B)
            s = calibrate_sigma(q, T, arm["eps"]); sigmas.append(s); eps_cl.append(epsilon_of(q, s, T))
    else: sigmas = [0.0] * N_CLIENTS
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    gvec = parameters_to_vector(model.parameters()).detach().clone(); clipfr = []
    for r in range(ROUNDS):
        deltas = []
        for k in range(N_CLIENTS):
            nv, cf = local_train(model, ps_grad, gvec, cdata[k][0], cdata[k][1], arm["mode"], arm["E"], gen, sigmas[k], hp); d = nv - gvec; clipfr.append(cf)
            if arm.get("topk"):                      # Top-K: keep the largest 'topk' fraction of coordinates; optional error feedback
                if arm.get("ef") and resid[k] is not None: d = d + resid[k]
                kk = max(1, int(arm["topk"] * d.numel())); thr = torch.topk(d.abs(), kk).values[-1]; sent = torch.where(d.abs() >= thr, d, torch.zeros_like(d))
                if arm.get("ef"): resid[k] = d - sent
                d = sent
            deltas.append(d)
        w = torch.tensor(sizes, dtype=torch.float32, device=dev); w = w / w.sum()
        gvec = gvec + (torch.stack(deltas) * w.view(-1, 1)).sum(0)
        if not torch.isfinite(gvec).all(): log("  non-finite weights -> run marked diverged"); break
    vector_to_parameters(gvec.clone(), model.parameters())
    acc = test_acc(model, D)
    rec = dict(alpha=("iid" if alpha is None else alpha), seed=seed, arm=arm["name"], block=arm.get("block", ""), mode=arm["mode"], E=arm["E"], eps_target=arm.get("eps", np.nan), lr=hp['lr'], clip=hp['clip'], B=hp['B'], topk=arm.get('topk', 0), ef=bool(arm.get('ef', False)), rounds=ROUNDS,
               n_train=len(D["ytr_np"]), min_client=min(sizes), max_client=max(sizes), sigma_min=min(sigmas), sigma_max=max(sigmas),
               eps_min_client=(min(eps_cl) if eps_cl else np.nan), eps_max_client=(max(eps_cl) if eps_cl else np.nan), frac_clipped=float(np.mean(clipfr)) if arm["mode"] == "dp" else np.nan,
               acc=acc, seconds=round(time.time() - t_start, 1), finite=bool(torch.isfinite(gvec).all()), client_sizes=json.dumps(sizes), client_sigmas=json.dumps([round(x, 4) for x in sigmas]), client_eps=json.dumps([round(x, 4) for x in eps_cl]))
    del model, ps_grad; torch.cuda.empty_cache(); return rec

# ---------------- plan: 3 blocks, in priority order ---------------------------------------------------------
def A(name, mode, E, eps=None, **kw):
    d = dict(name=name, mode=mode, E=E, **kw)
    if eps is not None: d["eps"] = eps
    return d
KEY = [A("nodp_E1", "nodp", 1, block="seeds"), A("nodp_E2", "nodp", 2, block="seeds"), A("dp_eps2_E1", "dp", 1, EPS_MAIN, block="seeds")]
SWEEP = [A("dp_eps2_E1_clip0.1", "dp", 1, EPS_MAIN, clip=0.1, block="sweep"), A("dp_eps2_E1_clip5", "dp", 1, EPS_MAIN, clip=5.0, block="sweep"),
         A("dp_eps2_E1_lr3e-4", "dp", 1, EPS_MAIN, lr=3e-4, block="sweep"), A("dp_eps2_E1_lr3e-3", "dp", 1, EPS_MAIN, lr=3e-3, block="sweep"),
         A("dp_eps2_E1_B128", "dp", 1, EPS_MAIN, B=128, block="sweep"), A("dp_eps2_E1_B256", "dp", 1, EPS_MAIN, B=256, block="sweep")]
TOPK = [A("nodp_E2_topk10", "nodp", 2, topk=0.1, block="topk"), A("nodp_E2_topk10_ef", "nodp", 2, topk=0.1, ef=True, block="topk")]
EPSB = [A("dp_eps8_E1", "dp", 1, 8.0, block="eps"), A("dp_eps16_E1", "dp", 1, 16.0, block="eps")]
E2B = [A("dp_eps2_E2", "dp", 2, EPS_MAIN, block="e2")]
if SMOKE: KEY = [KEY[2]]; SWEEP = [SWEEP[4]]; TOPK = [TOPK[1]]; EPSB = [EPSB[1]]; E2B = []
JOBS = [(al, sd, arm) for sd in SEEDS_NEW for al in ALPHAS for arm in KEY]
JOBS += [(al, sd, arm) for sd in EPS_SEEDS for al in ALPHAS for arm in EPSB if not (arm["name"] == "dp_eps8_E1" and sd == 42)]   # eps 8, seed 42 exists already
JOBS += [(None, SWEEP_SEED, arm) for arm in SWEEP]
JOBS += [(al, sd, arm) for sd in TOPK_SEEDS for al in ALPHAS for arm in TOPK]
JOBS += [(al, sd, arm) for (al, sd) in [(None, 44), (0.1, 43), (0.1, 44)] for arm in E2B]
log(f"plan: {len(JOBS)} runs: block1 key arms seeds {SEEDS_NEW}; block2 eps 8/16 seeds {EPS_SEEDS}; block3 sweep (IID, seed {SWEEP_SEED}); block4 dense vs Top-K seeds {TOPK_SEEDS}; block5 DP eps2 E2")

PRIOR = [('iid', 42, 'nodp_E1', 0.462), ('iid', 42, 'nodp_E2', 0.5495), ('iid', 42, 'dp_eps2_E1', 0.2476), ('0.1', 42, 'nodp_E1', 0.2857), ('0.1', 42, 'nodp_E2', 0.3655), ('0.1', 42, 'dp_eps2_E1', 0.1993), ('iid', 42, 'dp_eps2_E2', 0.2447), ('iid', 42, 'dp_eps8_E1', 0.2902), ('0.1', 42, 'dp_eps2_E2', 0.2159), ('0.1', 42, 'dp_eps8_E1', 0.2276), ('iid', 43, 'nodp_E1', 0.4622), ('iid', 43, 'nodp_E2', 0.5347), ('iid', 43, 'dp_eps2_E1', 0.2203), ('0.1', 43, 'nodp_E1', 0.2297), ('0.1', 43, 'nodp_E2', 0.2854), ('0.1', 43, 'dp_eps2_E1', 0.2043), ('iid', 43, 'dp_eps2_E2', 0.2354)]   # your first run (17 runs: seeds 42, 43); pooled with the new runs in the final tables
D = load_cifar(N_TRAIN, 10000)
ROWS = []; CSV = os.path.join(OUT, "results_resnet2.csv"); last_dp = [None]; last_nodp = [None]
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
    print("FULL RECORD:", json.dumps({k: (None if (isinstance(v, float) and v != v) else v) for k, v in rec.items()}), flush=True)   # every value of this run
    with open(os.path.join(OUT, "records.jsonl"), "a") as fh: fh.write(json.dumps({k: (None if (isinstance(v, float) and v != v) else v) for k, v in rec.items()}) + "\n")
    if len(ROWS) % 4 == 0: print(summary_table().round(4).to_string(index=False), flush=True)

# ---------------- final tables (new runs POOLED with the 17 runs of your first cell), contrasts with t-intervals, figure, report ----
new = pd.DataFrame(ROWS)
old = pd.DataFrame(PRIOR, columns=["alpha", "seed", "arm", "acc"]); old["source"] = "first_cell"
if len(new): new = new.assign(source="this_cell")
df = pd.concat([old, new[["alpha", "seed", "arm", "acc", "source"]] if len(new) else None], ignore_index=True)
df["alpha"] = df["alpha"].astype(str)
S = df.groupby(["alpha", "arm"]).agg(n=("acc", "size"), acc_mean=("acc", "mean"), acc_std=("acc", "std"), acc_min=("acc", "min"), acc_max=("acc", "max")).reset_index()
def PRINT_ALL(df_, title):
    log(title)
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 300, "display.max_colwidth", None):
        print(df_.to_string(index=False), flush=True)
if len(new): PRINT_ALL(pd.DataFrame(ROWS), "=== ALL NEW RUNS: EVERY COLUMN OF EVERY RUN (same as results_resnet2.csv; includes per-client sizes, sigmas and eps) ===")
PRINT_ALL(df.sort_values(["alpha", "arm", "seed"]), "=== ALL RUNS, NEW + EARLIER (alpha, seed, arm, acc, source) ===")
log("=== POOLED SUMMARY (accuracy; includes the 17 earlier runs, seeds 42 and 43) ===")
print(S.round(4).to_string(index=False), flush=True); S.to_csv(os.path.join(OUT, "summary_pooled.csv"), index=False); df.to_csv(os.path.join(OUT, "results_pooled.csv"), index=False)
lines = []
def pair(a, b, alpha):
    x = df[(df.alpha == alpha) & (df.arm == a)].set_index("seed").acc; y = df[(df.alpha == alpha) & (df.arm == b)].set_index("seed").acc
    idx = x.index.intersection(y.index); return (x[idx] - y[idx]) if len(idx) else None
CONTR = [("nodp_E2", "nodp_E1", "EPOCH EFFECT, non-private (E=2 minus E=1)"),
         ("nodp_E1", "dp_eps2_E1", "MATCHED-EPOCH DP COST at eps 2 (no-DP E=1 minus DP E=1)"),
         ("nodp_E2", "dp_eps2_E1", "ORIGINAL CONFOUNDED COMPARISON (no-DP E=2 minus DP E=1)"),
         ("nodp_E2", "nodp_E2_topk10", "TOP-K COST, no error feedback (dense E=2 minus Top-K 10%)"),
         ("nodp_E2", "nodp_E2_topk10_ef", "TOP-K COST, with error feedback (dense E=2 minus Top-K 10% + EF)"),
         ("nodp_E2_topk10_ef", "nodp_E2_topk10", "ERROR-FEEDBACK GAIN (Top-K+EF minus Top-K)"),
         ("dp_eps8_E1", "dp_eps2_E1", "GAIN FROM LARGER BUDGET (DP eps 8 minus eps 2, E=1)"),
         ("dp_eps16_E1", "dp_eps2_E1", "GAIN FROM LARGER BUDGET (DP eps 16 minus eps 2, E=1)"),
         ("nodp_E1", "dp_eps16_E1", "DP COST AT eps 16 (no-DP E=1 minus DP E=1)"),
         ("nodp_E2", "dp_eps2_E2", "MATCHED-EPOCH DP COST at eps 2 (no-DP E=2 minus DP E=2)")]
for alpha in ["iid", "0.1"]:
    for (a_, b_, what) in CONTR:
        d = pair(a_, b_, alpha)
        if d is None or not len(d): continue
        n = len(d); m = d.mean() * 100; ci = ""
        if n >= 3: h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) * 100 / math.sqrt(n); ci = f"  95% t-interval [{m - h:+.2f}, {m + h:+.2f}]"
        lines.append(f"alpha={alpha:<4} {what:<66} per-seed (pp): {np.round(d.values * 100, 2).tolist()}  mean {m:+.2f} pp (n={n}){ci}")
for an in [x["name"] for x in SWEEP]:
    for alpha in ["iid"]:
        v = df[(df.alpha == alpha) & (df.arm == an)].acc
        if len(v): lines.append(f"SWEEP alpha={alpha}  {an:<22} acc {v.iloc[0] * 100:.2f}%  (reference dp_eps2_E1 seed {SWEEP_SEED}: {df[(df.alpha == alpha) & (df.arm == 'dp_eps2_E1') & (df.seed == SWEEP_SEED)].acc.mean() * 100:.2f}%)")
log("=== CONTRASTS (percentage points; t-intervals only with n>=3 and are descriptive, not corrected for multiplicity) ==="); [print(s_, flush=True) for s_ in lines]
try:
    arms = ["nodp_E1", "nodp_E2", "dp_eps2_E1", "dp_eps8_E1", "dp_eps16_E1", "nodp_E2_topk10", "nodp_E2_topk10_ef"]; cols = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#F0E442", "#CC79A7", "#009E73"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, al in enumerate(["iid", "0.1"]):
        for j, an in enumerate(arms):
            v = df[(df.alpha == al) & (df.arm == an)].acc.values
            if len(v): ax.bar(i + (j - 3) * 0.12, v.mean() * 100, 0.11, color=cols[j], label=an if i == 0 else None); ax.scatter(np.full(len(v), i + (j - 3) * 0.12), v * 100, s=6, color="k", zorder=3)
    ax.axhline(10, color="grey", ls=":"); ax.set_xticks([0, 1]); ax.set_xticklabels(["IID", "alpha=0.1"]); ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=6, ncol=2, frameon=False)
    ax.set_title("ResNet-10 pooled over seeds; dots = seeds", fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(OUT, "resnet_fix2.png"), dpi=200); plt.close()
except Exception as e: log("figure failed:", repr(e)[:100])
rep = ["# ResNet-10 cell 2: report", "", f"- {len(new)} new runs in {elapsed_h():.2f} h on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}; plan had {len(JOBS)}. Pooled with the 17 earlier runs.",
       f"- ResNet-10 GroupNorm, {NPAR:,} parameters; {N_CLIENTS} clients; {ROUNDS} rounds; {N_TRAIN}-image training subset; full 10,000-image test set; AdamW; defaults lr {LR}, batch {B_SZ}, clip {CLIP_C}; delta {DELTA}.",
       "- DP: true Poisson sampling, per-client sigma (every client reaches the target eps). Per-client sizes, sigmas and eps are saved per run in results_resnet2.csv.", "", "## Pooled summary", "```", S.round(4).to_string(index=False), "```", "", "## Contrasts (pp)", "```"] + lines + ["```"]
open(os.path.join(OUT, "report_resnet2.md"), "w").write("\n".join(rep))
json.dump(dict(hours=elapsed_h(), new_runs=len(new), planned=len(JOBS), n_params=NPAR), open(os.path.join(OUT, "manifest2.json"), "w"))
zp = os.path.join(OUT, "resnet_cell2_package.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["results_resnet2.csv", "results_pooled.csv", "summary_pooled.csv", "report_resnet2.md", "manifest2.json", "resnet_fix2.png"]:
        if os.path.exists(os.path.join(OUT, f)): z.write(os.path.join(OUT, f), f)
log(f"FINISHED. Files in {OUT}: {os.path.basename(zp)} (results_resnet2.csv, results_pooled.csv, summary_pooled.csv, report_resnet2.md, resnet_fix2.png)")
print("\n".join(rep), flush=True)
log("=== results_resnet2.csv (raw file contents) ==="); print(open(CSV).read() if os.path.exists(CSV) else "(no new runs)", flush=True)
log("=== END OF OUTPUT ===")

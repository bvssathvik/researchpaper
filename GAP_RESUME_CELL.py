# =====================================================================================================
#  GAP-CLOSER  *RESUME*  CELL  -  ONE SELF-CONTAINED KAGGLE CELL
#
#  Finishes the run that stopped at G6 (Top-K compression, 30/63).  It
#    1. RELOADS every finished result from  /kaggle/working/gap_experiments/raw/results_<block>.csv
#       (or from any results_<block>.csv under /kaggle/input if you saved the earlier output as a dataset),
#    2. SKIPS what is already done and runs ONLY what is missing, in this priority order:
#         G6 compression -> G7 breakpoints -> per-round curves (plot 1 / convergence rounds) -> G5 Byzantine remainder
#         -> G4 fraud remainder -> G2 local-epochs remainder -> G8 extras (determinism, bootstrap CI, Ray) -> statistics,
#    3. regenerates ALL tables, the 4 mandatory plots, comm_cost_table.json, logs/comm_trace.json, report.md,
#       the practitioner guide and the ZIP, and PRINTS everything in the log.
#
#  IF /kaggle/working/gap_experiments/raw IS EMPTY (the earlier session was lost): upload the earlier results_*.csv files
#  as a Kaggle dataset and attach it; the cell will find them under /kaggle/input.  Without them it simply runs from scratch.
#  The earlier run used the fixed job order, so "skip the first N rows of a block" is exact (failed runs are saved as FAILED rows).
#  The per-round curves of G1 were held in memory only and are lost; this cell re-runs a small curve set (2 seeds) for them.
#  Caps below apply ONLY to the remaining work of each block.
# =====================================================================================================


PROFILE = "standard"          # must be the SAME profile as the run being resumed
ALLOW_DOWNLOAD = True         # fraud data: Kaggle input or OpenML
CIFAR_DOWNLOAD = False        # keep False: add the CIFAR archive as a Kaggle dataset instead
BUDGET_HOURS = 9.5            # for THIS session (a fresh 12 h Kaggle session leaves room for upload/saving)
RESUME = True
RESUME_CAPS = dict(sel=0.1, base=0.1, fedx=0.1, eabl=0.8, epsf=0.4, epsc=0.1, byz=0.8, comp=1.6, brk=1.0, curves=0.5)   # hours for the REMAINING part of each block
CONFIG_YAML = "configs/fl_sweep.yaml"   # if this file exists next to the script, its values override the profile (used by `make run-all`)

import os, sys, time, json, math, random, platform, subprocess, warnings, glob, shutil, pickle, tarfile
warnings.filterwarnings("ignore")
try:
    import imblearn  # noqa
except Exception:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'imbalanced-learn'], check=False)
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, vmap, grad
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from scipy import stats
from scipy.special import gammaln, logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T0 = time.time()
OUT = "/kaggle/working/gap_experiments" if os.path.exists("/kaggle/working") else os.path.abspath("gap_experiments")
for sub in ["", "figures", "tables", "raw", "results/fl_dp_curves", "logs", "configs"]: os.makedirs(os.path.join(OUT, sub), exist_ok=True)
DATA_DIR = os.path.join(OUT, "_data"); os.makedirs(DATA_DIR, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROF = {
 "smoke": dict(dp_rounds=2, eabl_rounds=2, seeds5=[42], seeds_dp=[42], fraud_max_rows=12000, sel_rounds=1, central_epochs=2, fl_rounds=2, alphas=[0.1, None], E_list=[1, 2], E_dp=[1],
               eps_fraud=[2.0], cifar_eps=[8.0], cifar_opts=[("adamw", 1e-3)], byz_rounds=2, byz_attacks=["none", "signflip"], byz_aggs=["mean", "krum"],
               comp_rounds=2, comp_ratios=[1.0, 0.1], brk_alphas=[0.3, 0.05], brk_sigmas=[0.15, 2.0], cifar_n_train=1000, cifar_n_test=300, cifar_rounds=2,
               cap=dict(sel=.1, base=.1, fedx=.1, eabl=.1, epsf=.1, epsc=.1, byz=.1, comp=.1, brk=.1)),
 "lite": dict(dp_rounds=8, eabl_rounds=6, seeds5=[42, 43, 44], seeds_dp=[42, 43], fraud_max_rows=None, sel_rounds=8, central_epochs=15, fl_rounds=15, alphas=[0.1, 0.5, 1.0, None], E_list=[1, 5, 20], E_dp=[1],
               eps_fraud=[0.5, 2.0, 5.0], cifar_eps=[8.0, 128.0], cifar_opts=[("adamw", 1e-3), ("sgd", 0.1)], byz_rounds=8, byz_attacks=["none", "signflip", "scaling"],
               byz_aggs=["mean", "median", "krum", "multikrum"], comp_rounds=15, comp_ratios=[1.0, 0.1, 0.01], brk_alphas=[0.3, 0.1, 0.05, 0.02], brk_sigmas=[0.05, 0.15, 1.0, 4.0],
               cifar_n_train=10000, cifar_n_test=5000, cifar_rounds=15,
               cap=dict(sel=.3, base=.4, fedx=.6, eabl=.6, epsf=.5, epsc=.6, byz=.4, comp=.3, brk=.3)),
 "standard": dict(dp_rounds=15, eabl_rounds=10, seeds5=[42, 43, 44, 45, 46], seeds_dp=[42, 43, 44], fraud_max_rows=None, sel_rounds=15, central_epochs=30, fl_rounds=30, alphas=[0.1, 0.5, 1.0, None], E_list=[1, 5, 20], E_dp=[1, 5],
               eps_fraud=[0.5, 1.0, 2.0, 5.0, 10.0], cifar_eps=[2.0, 8.0, 32.0, 128.0], cifar_opts=[("adamw", 1e-3), ("sgd", 0.1)], byz_rounds=15,
               byz_attacks=["none", "signflip", "gaussian", "scaling"], byz_aggs=["mean", "median", "trimmed_mean", "krum", "multikrum"], comp_rounds=30, comp_ratios=[1.0, 0.25, 0.10, 0.01],
               brk_alphas=[0.3, 0.1, 0.05, 0.02], brk_sigmas=[0.05, 0.15, 0.5, 1.0, 2.0, 5.0], cifar_n_train=10000, cifar_n_test=5000, cifar_rounds=20,
               cap=dict(sel=.5, base=.8, fedx=1.6, eabl=2.0, epsf=1.5, epsc=2.0, byz=1.2, comp=1.0, brk=.8)),
}
PROFILE = os.environ.get("FL_PROFILE", PROFILE)
P = PROF[PROFILE]
P["cap"] = {**P["cap"], **RESUME_CAPS}
for _cfg in [CONFIG_YAML, os.path.join(os.getcwd(), CONFIG_YAML)]:
    if os.path.exists(_cfg) and os.environ.get("FL_USE_YAML", "0") == "1":
        try:
            import yaml; _y = yaml.safe_load(open(_cfg)) or {}
            for _k, _v in (_y.get("overrides") or {}).items(): P[_k] = _v
            print("loaded overrides from", _cfg, list((_y.get("overrides") or {}).keys())); break
        except Exception as _e: print("could not read", _cfg, _e)
N_CLIENTS, DELTA, CLIP_C, WD, POS_WEIGHT, BYZ_F = 10, 1e-5, 1.0, 1e-4, 20.0, 2   # BYZ_F=2 attackers of 10 (Krum needs n>=2f+3 -> f<=3)
ATTACK_STRENGTH = dict(signflip=3.0, gaussian=3.0, scaling=10.0)

def elapsed_h(): return (time.time() - T0) / 3600.0
def log(*a): print(f"[{elapsed_h():5.2f}h]", *a, flush=True)
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
log(f"PROFILE={PROFILE} device={dev} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

# ---------------- accountant (identical to the first cell; matched Opacus to 4 decimals) -------------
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

# ---------------- data ---------------------------------------------------------------------------------
DATA_FLAGS = dict(cifar_source="not loaded", fraud_source="?")
def load_fraud():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    X = y = None
    try:
        for pth in glob.glob("/kaggle/input/**/creditcard*.csv", recursive=True)[:1]:
            df = pd.read_csv(pth); y = df["Class"].values.astype(int); X = df.drop(columns=["Class"]).values.astype(np.float64)
            DATA_FLAGS["fraud_source"] = f"REAL credit-card fraud ({pth})"
        if X is None:
            if not ALLOW_DOWNLOAD: raise RuntimeError("downloads disabled")
            from sklearn.datasets import fetch_openml
            d = fetch_openml(data_id=1597, as_frame=True, parser="auto")
            X = d.data.values.astype(np.float64); y = d.target.astype(int).values
            DATA_FLAGS["fraud_source"] = "REAL credit-card fraud (OpenML id 1597)"
    except Exception as e:
        log(f"Credit-card data unavailable ({type(e).__name__}). Using SYNTHETIC tabular data.")
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=60000, n_features=30, n_informative=14, n_redundant=4, weights=[0.99, 0.01], class_sep=1.2, flip_y=0.002, random_state=0)
        DATA_FLAGS["fraud_source"] = "SYNTHETIC (NOT the credit-card dataset)"
    if P["fraud_max_rows"] and len(y) > P["fraud_max_rows"]:
        keep = np.concatenate([np.where(y == 1)[0], np.random.RandomState(0).permutation(np.where(y == 0)[0])[: P["fraud_max_rows"]]]); X, y = X[keep], y[keep]
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=2024)      # same split as run 1
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=2024)
    sc = StandardScaler().fit(Xtr)
    t = lambda A: torch.tensor(sc.transform(A), dtype=torch.float32).to(dev)
    return dict(ytr_np=ytr, Xtr=t(Xtr), ytr=torch.tensor(ytr).float().to(dev), Xva=t(Xva), yva=yva, Xte=t(Xte), yte=yte, n_feat=Xtr.shape[1])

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

def load_cifar():
    d = find_cifar_dir(); rng = np.random.RandomState(0); n_tr, n_te = P["cifar_n_train"], P["cifar_n_test"]
    if d is None and CIFAR_DOWNLOAD:
        import torchvision; torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True); d = os.path.join(DATA_DIR, "cifar-10-batches-py")
    if d is None: return None
    def rd(f):
        with open(os.path.join(d, f), "rb") as fh: b = pickle.load(fh, encoding="bytes")
        return b[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(b[b"labels"])
    parts = [rd(f"data_batch_{i}") for i in range(1, 6)]
    Xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts]); Xte, yte = rd("test_batch")
    def sub(X, y, n):
        idx = np.concatenate([rng.permutation(np.where(y == c)[0])[: n // 10] for c in range(10)]); return X[idx], y[idx]
    Xtr, ytr = sub(Xtr, ytr, n_tr); Xte, yte = sub(Xte, yte, n_te)
    mean = np.array([0.4914, 0.4822, 0.4465]); std = np.array([0.2470, 0.2435, 0.2616])
    f = lambda X: torch.tensor(((X / 255.0 - mean) / std).transpose(0, 3, 1, 2), dtype=torch.float32)
    DATA_FLAGS["cifar_source"] = f"REAL CIFAR-10 (local files: {d})"
    return dict(Xtr=f(Xtr).to(dev), ytr=torch.tensor(ytr).long().to(dev), Xte=f(Xte).to(dev), yte=torch.tensor(yte).long().to(dev))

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

# ---------------- models -------------------------------------------------------------------------------
def GN(c): return nn.GroupNorm(min(8, c), c)
class SmallCNN(nn.Module):
    def __init__(s, nc=10):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), GN(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), GN(64), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 128, 3, 1, 1), GN(128), nn.ReLU(), nn.MaxPool2d(2))
        s.fc = nn.Linear(128 * 16, nc)
    def forward(s, x): return s.fc(s.f(x).flatten(1))
class MLP(nn.Module):
    def __init__(s, d):
        super().__init__(); s.n = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.n(x)
def build_model(name, d=None): return SmallCNN() if name == "smallcnn" else MLP(d)

# ---------------- losses / per-sample grads / local training --------------------------------------------
LOSS_PW = [POS_WEIGHT]          # weight placed INSIDE the loss (this is what clipping cancels)
def loss_sum(out, y, task):
    if task == "cifar": return F.cross_entropy(out, y, reduction="sum")
    l = F.binary_cross_entropy_with_logits(out.reshape(-1), y.float(), reduction="none")
    return (l * (1 + (LOSS_PW[0] - 1) * y.float())).sum()
def build_ps_grad(model, task):
    buffers = {k: v for k, v in model.named_buffers()}
    def f(params, x, yv):
        out = functional_call(model, (params, buffers), (x.unsqueeze(0),))
        if task == "cifar": return F.cross_entropy(out, yv.unsqueeze(0))
        l = F.binary_cross_entropy_with_logits(out.reshape(-1), yv.float().reshape(-1), reduction="sum")
        return l * (1 + (LOSS_PW[0] - 1) * yv.float())
    return vmap(grad(f), in_dims=(None, 0, 0))

def add_prox(model, gvec, mu):
    off = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel(); p.grad.add_(mu * (p.data - gvec[off:off + n].view_as(p.data))); off += n
def local_train(model, ps_grad, gvec, X, y, arm, task, gen, sigma, chunk, diag=None):
    """arm: mode in {nodp, clip, dp}; opt in {adamw, sgd}; lr; post_w = class weight applied AFTER clipping (DP-valid:
    positive-example sensitivity becomes post_w*C, so noise std = sigma*C*max(1,post_w))."""
    vector_to_parameters(gvec.clone(), model.parameters()); model.train()
    n = len(X); B = min(arm["B"], n); q = B / n; steps = arm["epochs"] * math.ceil(n / B)
    lr = arm.get("lr", 1e-3)
    opt = torch.optim.SGD(model.parameters(), lr=lr) if arm.get("opt") == "sgd" else torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    names = [k for k, _ in model.named_parameters()]
    pw = float(arm.get("post_w", 1.0)); Cmax = CLIP_C * max(1.0, pw); mu = float(arm.get("mu", 0.0))
    for _ in range(steps):
        idx = torch.arange(n, device=dev) if q >= 1.0 else (torch.rand(n, generator=gen, device=dev) < q).nonzero().squeeze(1)
        if idx.numel() == 0: continue
        if arm["mode"] == "nodp":
            out = model(X[idx]); loss = loss_sum(out, y[idx], task) / B
            opt.zero_grad(set_to_none=True); loss.backward()
            if mu > 0: add_prox(model, gvec, mu)
            opt.step(); continue
        params = {k: v.detach() for k, v in model.named_parameters()}
        acc = {k: torch.zeros_like(v) for k, v in params.items()}; nclip = 0; normsum = 0.0
        for s in range(0, idx.numel(), chunk):
            ii = idx[s:s + chunk]; g = ps_grad(params, X[ii], y[ii])
            norms = torch.sqrt(sum(g[k].reshape(len(ii), -1).pow(2).sum(1) for k in names))
            fac = (CLIP_C / (norms + 1e-6)).clamp(max=1.0)
            if pw != 1.0 and task == "fraud": fac = fac * (1 + (pw - 1) * y[ii].float())
            nclip += int((norms > CLIP_C).sum()); normsum += float(norms.sum())
            for k in names: acc[k] += (g[k] * fac.view(-1, *([1] * (g[k].dim() - 1)))).sum(0)
        sig_n = float(torch.sqrt(sum(a.pow(2).sum() for a in acc.values())))
        npar = sum(a.numel() for a in acc.values())
        for k, p in model.named_parameters():
            gk = acc[k]
            if arm["mode"] == "dp" and sigma > 0: gk = gk + torch.randn(gk.shape, generator=gen, device=dev) * (sigma * Cmax)
            p.grad = gk / B
        if mu > 0: add_prox(model, gvec, mu)      # proximal term is a public function of weights: no privacy cost
        opt.step()
        if diag is not None:
            diag.append(dict(npos=float(y[idx].sum()) if task == "fraud" else np.nan, bsz=int(idx.numel()), frac_clipped=nclip / idx.numel(),
                             mean_norm=normsum / idx.numel(), signal=sig_n, noise=(sigma * Cmax * math.sqrt(npar) if arm["mode"] == "dp" else 0.0)))
    return parameters_to_vector(model.parameters()).detach().clone()

@torch.no_grad()
def predict(model, X, bs=4000):
    model.eval(); return torch.cat([model(X[s:s + bs]) for s in range(0, len(X), bs)])

def fraud_metrics(model, D):
    pv = torch.sigmoid(predict(model, D["Xva"]).reshape(-1)).cpu().numpy(); pt = torch.sigmoid(predict(model, D["Xte"]).reshape(-1)).cpu().numpy()
    yv, yt = D["yva"], D["yte"]
    prec, rec, thr = precision_recall_curve(yv, pv); f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    thr_val = float(thr[int(np.argmax(f1s))]) if len(thr) else 0.5
    pred = (pt >= thr_val).astype(int); tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
    p_ = tp / max(tp + fp, 1); r_ = tp / max(tp + fn, 1)
    prc, rcc, _ = precision_recall_curve(yt, pt)
    return dict(auroc=roc_auc_score(yt, pt), auprc=average_precision_score(yt, pt), val_auroc=roc_auc_score(yv, pv), val_auprc=average_precision_score(yv, pv),
                f1_valthr=2 * p_ * r_ / max(p_ + r_, 1e-12), precision_valthr=p_, recall_valthr=r_,
                f1_ORACLE_test_selected=float(np.max(2 * prc[:-1] * rcc[:-1] / np.maximum(prc[:-1] + rcc[:-1], 1e-12))),
                score_pos_mean=float(pt[yt == 1].mean()), score_neg_mean=float(pt[yt == 0].mean()), score_unique=int(len(np.unique(np.round(pt, 6)))),
                prevalence_test=float(yt.mean()), prevalence_val=float(yv.mean()))
def cifar_metrics(model, D): return dict(acc=float((predict(model, D["Xte"]).argmax(1) == D["yte"]).float().mean().item()))

# ---------------- aggregation / attacks / compression ---------------------------------------------------
def aggregate(U, w, name, f, mal):
    n = U.shape[0]; info = {}
    if name == "mean":
        ww = torch.tensor(w, dtype=U.dtype, device=U.device); ww = ww / ww.sum(); return (U * ww[:, None]).sum(0), info
    if name == "median": return U.median(dim=0).values, info
    if name == "trimmed_mean":
        ff = f if 2 * f < n else 0; S, _ = U.sort(dim=0); return S[ff:n - ff].mean(0), info
    if name in ("krum", "multikrum"):
        D = torch.cdist(U, U, compute_mode="donot_use_mm_for_euclid_dist") ** 2; D.fill_diagonal_(float("inf"))
        m = max(n - f - 2, 1); scores = torch.sort(D, dim=1).values[:, :m].sum(1); order = torch.argsort(scores)
        sel = order[:1] if name == "krum" else order[: max(n - f, 1)]
        info["mal_selected_frac"] = float(np.mean([int(i) in mal for i in sel.tolist()])) if len(mal) else 0.0
        return U[sel].mean(0), info
    raise ValueError(name)
def apply_attack(U, mal, attack, gen):
    U = U.clone()
    for i in mal:
        u = U[i]
        if attack == "signflip": U[i] = -ATTACK_STRENGTH["signflip"] * u
        elif attack == "gaussian":
            z = torch.randn(u.shape, generator=gen, device=u.device); U[i] = z / (z.norm() + 1e-12) * ATTACK_STRENGTH["gaussian"] * u.norm()
        elif attack == "scaling": U[i] = ATTACK_STRENGTH["scaling"] * u
    return U
def topk_sparsify(d, ratio):
    k = max(1, int(ratio * d.numel())); idx = torch.topk(d.abs(), k).indices; out = torch.zeros_like(d); out[idx] = d[idx]; return out

# ---------------- federated runner ---------------------------------------------------------------------
SMOTE_RATIO = 0.1
def smote_cdata(D, parts, seed):
    """Local SMOTE per client (the paper's fraud pipeline). Data-dependent preprocessing OUTSIDE the DP accountant."""
    from imblearn.over_sampling import SMOTE
    Xall = D["Xtr"].cpu().numpy(); out = []
    for k, idx in enumerate(parts):
        Xc, yc = Xall[idx], D["ytr_np"][idx]; pos = int(yc.sum()); neg = len(yc) - pos; target = int(SMOTE_RATIO * neg)
        if pos >= 2 and target > pos: Xr, yr = SMOTE(sampling_strategy={1: target}, k_neighbors=min(5, pos - 1), random_state=seed + k).fit_resample(Xc, yc)
        else: Xr, yr = Xc, yc
        out.append((torch.tensor(Xr, dtype=torch.float32).to(dev), torch.tensor(yr).float().to(dev)))
    return out
_pc = {}
def get_parts(y_np, alpha, seed, min_size):
    key = (alpha, seed, len(y_np))
    if key not in _pc:
        rng = np.random.RandomState(seed * 7919 + (0 if alpha is None else int(alpha * 1000)))
        _pc[key] = dirichlet_partition(y_np, N_CLIENTS, alpha, rng, min_size)
    return _pc[key]


# ---------------- runners ------------------------------------------------------------------------------
CURVES, SCORES = {}, {}
_RID = [0]
def quick_metric(model, D, task):
    if task == "cifar": return cifar_metrics(model, D)["acc"]
    pt = torch.sigmoid(predict(model, D["Xte"]).reshape(-1)).cpu().numpy()
    return float(average_precision_score(D["yte"], pt))
def primary(task): return "acc" if task == "cifar" else "auprc"

def prep_clients(task, D, alpha, seed, arm):
    y_np = D["ytr_np"] if task == "fraud" else D["ytr"].cpu().numpy()
    parts = get_parts(y_np, alpha, seed, 200 if task == "fraud" else 50)
    if task == "fraud" and arm.get("imb") == "smote": cdata = smote_cdata(D, parts, seed)
    else: cdata = [(D["Xtr"][torch.tensor(p, device=dev)], D["ytr"][torch.tensor(p, device=dev)]) for p in parts]
    LOSS_PW[0] = POS_WEIGHT if (task == "fraud" and arm.get("imb", "pw") == "pw") else 1.0
    return cdata

def run_fl(task, D, model_name, alpha, seed, arm, rounds, byz=None, comp=None, f_assumed=None, curve=False, want_diag=False, keep_scores=False, guard=False):
    """arm keys: name, mode{nodp,clip,dp}, B, epochs, opt, lr, imb, post_w, eps | sigma_fixed, mu (FedProx).  Returns one result row."""
    t_start = time.time(); set_seed(seed)
    model = build_model(model_name, D.get("n_feat")).to(dev)
    ps_grad = build_ps_grad(model, task) if arm["mode"] != "nodp" else None
    cdata = prep_clients(task, D, alpha, seed, arm)
    sigmas, eps_ach = [], []
    if arm["mode"] == "dp":
        for (Xc, _) in cdata:
            n = len(Xc); B = min(arm["B"], n); q = B / n; T = rounds * arm["epochs"] * math.ceil(n / B)
            s = arm["sigma_fixed"] if arm.get("sigma_fixed") is not None else calibrate_sigma(q, T, arm["eps"])
            sigmas.append(s); eps_ach.append(epsilon_of(q, s, T))
    else: sigmas = [0.0] * N_CLIENTS
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    gvec = parameters_to_vector(model.parameters()).detach().clone(); npar = gvec.numel()
    mal = set(np.random.RandomState(seed + 99).choice(N_CLIENTS, byz["f"], replace=False).tolist()) if (byz and byz["attack"] != "none") else set()
    resid = [torch.zeros_like(gvec) for _ in range(N_CLIENTS)] if (comp and comp["ratio"] < 1 and comp["ef"]) else None
    diag = [] if want_diag else None; drift = []; mal_sel = []; f_srv = 0
    up_bytes = []; met_curve = []; lr_scale = 1.0; reductions = 0; best_m = -1.0; best_vec = gvec.clone(); bad = 0; diverged = False; nonfinite = 0; rounds_run = rounds; alert = ""
    dense_b = 4 * npar
    for r in range(rounds):
        arm_eff = arm if lr_scale == 1.0 else {**arm, "lr": arm.get("lr", 1e-3) * lr_scale}
        deltas, ws = [], []
        for k in range(N_CLIENTS):
            Xc, yc = cdata[k]
            nv = local_train(model, ps_grad, gvec, Xc, yc, arm_eff, task, gen, sigmas[k], 256, diag)
            d = nv - gvec
            if want_diag: drift.append(float(d.norm()))
            if comp and comp["ratio"] < 1:
                if resid is not None: d = d + resid[k]
                sp = topk_sparsify(d, comp["ratio"])
                if resid is not None: resid[k] = d - sp
                d = sp
            deltas.append(d); ws.append(len(Xc))
        # measured payload per client this round: dense fp32, or (value fp32 + index int32) for the k kept entries
        kept = [int((d != 0).sum()) for d in deltas]
        up_bytes.append(float(np.mean([min(dense_b, 8 * kk) if (comp and comp["ratio"] < 1) else dense_b for kk in kept])))
        U = torch.stack(deltas)
        if mal: U = apply_attack(U, mal, byz["attack"], gen)
        f_srv = f_assumed if f_assumed is not None else (byz["f"] if byz else 0)
        agg, info = aggregate(U, ws, byz["agg"] if byz else "mean", f_srv, mal)
        if "mal_selected_frac" in info: mal_sel.append(info["mal_selected_frac"])
        gvec = gvec + agg
        if not torch.isfinite(gvec).all():
            nonfinite += 1; diverged = True
            gvec = best_vec.clone() if guard else torch.nan_to_num(gvec, nan=0.0, posinf=0.0, neginf=0.0)
            if guard: lr_scale *= 0.5; reductions += 1; alert += f"r{r+1}:nonfinite->lr/2;"
        if curve or guard:
            vector_to_parameters(gvec.clone(), model.parameters()); m = quick_metric(model, D, task); met_curve.append(m)
            if guard:
                if m > best_m: best_m = m; best_vec = gvec.clone(); bad = 0
                elif r >= 2 and m < 0.5 * best_m: bad += 1
                else: bad = 0
                if bad >= 3:
                    diverged = True; reductions += 1; alert += f"r{r+1}:metric<0.5*best x3->restore best,lr/2;"; gvec = best_vec.clone(); lr_scale *= 0.5; bad = 0
                if reductions > 2: rounds_run = r + 1; alert += "EARLY_STOP;"; break
    vector_to_parameters((best_vec if (guard and reductions > 2) else gvec).clone(), model.parameters())
    met = cifar_metrics(model, D) if task == "cifar" else fraud_metrics(model, D)
    rec = dict(task=task, model=model_name, alpha=("iid" if alpha is None else alpha), seed=seed, arm=arm["name"], mode=arm["mode"],
               eps_target=arm.get("eps", np.nan), sigma_fixed=arm.get("sigma_fixed", np.nan), mu=arm.get("mu", 0.0), B=arm["B"], opt=arm.get("opt", "adamw"),
               lr=arm.get("lr", 1e-3), post_w=arm.get("post_w", 1.0), imb=arm.get("imb", "pw"), epochs=arm["epochs"], rounds=rounds, rounds_run=rounds_run,
               sigma_min=min(sigmas), sigma_max=max(sigmas), eps_max_achieved=(max(eps_ach) if eps_ach else np.nan),
               attack=(byz["attack"] if byz else "none"), aggregator=(byz["agg"] if byz else "mean"), f_true=len(mal), f_assumed=(f_srv if byz else 0),
               mal_selected_frac=(float(np.mean(mal_sel)) if mal_sel else np.nan), topk_ratio=(comp["ratio"] if comp else 1.0), error_feedback=(comp["ef"] if comp else False),
               n_params=npar, comm_up_MB_per_client_round=float(np.mean(up_bytes)) / 1e6, comm_down_MB_per_client_round=dense_b / 1e6,
               comm_up_MB_per_client_total=float(np.sum(up_bytes)) / 1e6, diverged=diverged, nonfinite_events=nonfinite, lr_reductions=reductions, guard_alert=alert,
               final_lr_scale=lr_scale, seconds=round(time.time() - t_start, 1))
    if diag:
        dd = pd.DataFrame(diag)
        rec.update(diag_npos_per_batch=dd.npos.mean(), diag_frac_clipped=dd.frac_clipped.mean(), diag_signal_over_noise=(dd.signal.mean() / dd.noise.mean()) if dd.noise.mean() > 0 else np.nan)
    rec.update(met); rec["primary"] = rec[primary(task)]
    if curve or guard or keep_scores:
        _RID[0] += 1; rid = _RID[0]; rec["run_id"] = rid
        if curve or guard: CURVES[rid] = dict(metric=met_curve, up_bytes_per_client=up_bytes, cum_up_MB=list(np.cumsum(up_bytes) / 1e6), meta={k: rec[k] for k in ["task", "alpha", "seed", "arm", "mu", "epochs", "topk_ratio", "error_feedback", "eps_target"]})
        if keep_scores and task == "fraud": SCORES[rid] = (torch.sigmoid(predict(model, D["Xte"]).reshape(-1)).cpu().numpy(), D["yte"].copy())
    del model, ps_grad
    return rec

def run_central(task, D, model_name, seed, epochs, B, opt, lr):
    t = time.time(); set_seed(seed); model = build_model(model_name, D.get("n_feat")).to(dev)
    LOSS_PW[0] = POS_WEIGHT if task == "fraud" else 1.0
    gen = torch.Generator(device=dev); gen.manual_seed(seed); g0 = parameters_to_vector(model.parameters()).detach().clone()
    nv = local_train(model, None, g0, D["Xtr"], D["ytr"], dict(mode="nodp", B=B, epochs=epochs, opt=opt, lr=lr), task, gen, 0.0, 256, None)
    vector_to_parameters(nv.clone(), model.parameters())
    met = cifar_metrics(model, D) if task == "cifar" else fraud_metrics(model, D)
    rec = dict(task=task, arm="centralized", alpha="n/a", seed=seed, epochs=epochs, B=B, opt=opt, lr=lr, n_train=len(D["Xtr"]), seconds=round(time.time() - t, 1)); rec.update(met); rec["primary"] = rec[primary(task)]
    return rec

def run_local_only(task, D, model_name, alpha, seed, epochs, B, opt, lr):
    """Each client trains ALONE on its own partition (no aggregation) for `epochs` epochs; each model is scored on the SHARED global test set."""
    t = time.time(); arm = dict(mode="nodp", B=B, epochs=epochs, opt=opt, lr=lr, imb="pw")
    cdata = prep_clients(task, D, alpha, seed, arm); ms = []
    for k, (Xc, yc) in enumerate(cdata):
        set_seed(seed * 100 + k); model = build_model(model_name, D.get("n_feat")).to(dev)
        gen = torch.Generator(device=dev); gen.manual_seed(seed * 100 + k); g0 = parameters_to_vector(model.parameters()).detach().clone()
        nv = local_train(model, None, g0, Xc, yc, arm, task, gen, 0.0, 256, None); vector_to_parameters(nv.clone(), model.parameters())
        ms.append(quick_metric(model, D, task)); del model
    rec = dict(task=task, arm="local_only", alpha=("iid" if alpha is None else alpha), seed=seed, epochs=epochs, B=B, opt=opt, lr=lr, seconds=round(time.time() - t, 1),
               primary=float(np.mean(ms)), local_mean=float(np.mean(ms)), local_best=float(np.max(ms)), local_worst=float(np.min(ms)))
    rec[primary(task)] = rec["primary"]; return rec

RESULTS, STATUS = {}, {}
def _norm_alpha(v):
    if isinstance(v, str):
        try: return float(v)
        except Exception: return v
    return v
def load_prev(name):
    cands = [os.path.join(OUT, "raw", f"results_{name}.csv")] + sorted(glob.glob(f"/kaggle/input/**/results_{name}.csv", recursive=True)) + sorted(glob.glob(os.path.join(os.getcwd(), "**", f"results_{name}.csv"), recursive=True))
    for c in cands:
        if os.path.exists(c):
            try:
                d = pd.read_csv(c)
                if "alpha" in d.columns: d["alpha"] = d["alpha"].map(_norm_alpha)
                rows = [{k: v for k, v in r.items()} for r in d.to_dict("records")]
                log(f"  resume: loaded {len(rows)} saved rows for block '{name}' from {c}"); return rows
            except Exception as e: log("  resume: could not read", c, e)
    return []
def run_grid(name, jobs, cap_h, label):
    prev = load_prev(name) if RESUME else []
    RESULTS[name] = list(prev); start = len(prev); t0 = time.time(); trunc = False
    if start >= len(jobs): log(f"{label}: already complete ({start}/{len(jobs)}) - skipped")
    for i, job in enumerate(jobs):
        if i < start: continue
        if (time.time() - t0) / 3600 > cap_h or elapsed_h() > BUDGET_HOURS: trunc = True; break
        try: r = job(); r["block"] = name; RESULTS[name].append(r)
        except Exception as e:
            log(f"  run failed in {name}: {type(e).__name__}: {str(e)[:150]}"); RESULTS[name].append(dict(block=name, arm="FAILED", error=str(e)[:200]))
        if (i + 1) % 5 == 0 or i + 1 == len(jobs):
            pd.DataFrame(RESULTS[name]).to_csv(os.path.join(OUT, "raw", f"results_{name}.csv"), index=False); log(f"  {label}: {i + 1}/{len(jobs)}")
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    if len(RESULTS[name]): pd.DataFrame(RESULTS[name]).to_csv(os.path.join(OUT, "raw", f"results_{name}.csv"), index=False)
    done = sum(1 for r in RESULTS[name] if r.get("arm") != "FAILED")
    STATUS[name] = dict(planned=len(jobs), completed=done, truncated=bool(trunc or len(RESULTS[name]) < len(jobs)), resumed_rows=start); log(f"{label}: completed {done}/{len(jobs)}{' (STILL TRUNCATED)' if STATUS[name]['truncated'] else ''}")
    try:   # ---- print this block's results to the LOG right now (so they are in the console output, not only in files) ----
        _d = pd.DataFrame([r for r in RESULTS[name] if r.get("arm") != "FAILED"])
        if len(_d):
            _g = [c for c in ["task", "brk", "alpha", "arm", "aggregator", "attack", "f_assumed", "topk_ratio", "error_feedback", "sigma_fixed", "cand"] if c in _d.columns]
            _m = [c for c in ["primary", "auprc", "auroc", "acc", "val_auprc", "f1_valthr", "comm_up_MB_per_client_round", "eps_max_achieved", "diverged", "rounds_run"] if c in _d.columns]
            _d[_g] = _d[_g].astype(str); _t = _d.groupby(_g, dropna=False)[_m].mean(numeric_only=True).round(4); _t.insert(0, "n", _d.groupby(_g, dropna=False).size())
            print(f"\n----- RESULTS SO FAR: {label} (mean over seeds; n = runs) -----"); print(_t.head(250).to_string()); print(flush=True)
    except Exception as _e: print("could not print block summary:", _e)


# =====================================================================================================
#  DATA
# =====================================================================================================
log("=== loading data ===")
FD = load_fraud(); prev = FD["ytr_np"].mean()
log("fraud:", DATA_FLAGS["fraud_source"], "| train", len(FD["ytr_np"]), "| train fraud rate %.4f%%" % (100 * prev))
CD = load_cifar()
log("cifar:", DATA_FLAGS["cifar_source"] if CD is not None else "NOT FOUND -> CIFAR blocks skipped (add cifar-10-python.tar.gz as a Kaggle dataset)")
TASKS = ["fraud"] + (["cifar"] if CD is not None else [])
DATA = {"fraud": FD, "cifar": CD}
MODEL = {"fraud": "mlp", "cifar": "smallcnn"}
ROUNDS = {"fraud": P["fl_rounds"], "cifar": P["cifar_rounds"]}
DPR = {"fraud": P["dp_rounds"], "cifar": P["cifar_rounds"]}
S5, SD = P["seeds5"], P["seeds_dp"]
AL_ALL = P["alphas"]; AL_SUB = [a for a in AL_ALL if a in (0.1, 0.5, None)] or AL_ALL
CB = 32
def Fstd(name="nodp", **kw): d = dict(name=name, mode="nodp", B=256, opt="adamw", lr=1e-3, imb="pw", post_w=1.0, epochs=1); d.update(kw); return d      # standard fraud FL arm
def Cstd(name, mode, opt="adamw", lr=1e-3, **kw): d = dict(name=name, mode=mode, B=CB, opt=opt, lr=lr, epochs=1); d.update(kw); return d             # CIFAR FL arm
def std_arm(task, name="nodp", **kw): return Fstd(name, **kw) if task == "fraud" else Cstd(name, "nodp", **kw)

# =====================================================================================================
#  G3  SELECT THE FRAUD DP CONFIGURATION BY VALIDATION AUPRC (test never used)
# =====================================================================================================
log("=== G3: select fraud DP config on VALIDATION AUPRC (alpha=0.3, eps=2, seed 42) ===")
CANDS = {   # name: (config, dp_valid).  Pruned using the patch-cell run: every AdamW + DP config collapsed to chance (val AUPRC 0.0009);
            # only SGD lr 0.1 with the class weight applied AFTER clipping (post20) at batch 256 trained (val AUPRC 0.661).
 "B256_sgd0.1_post20":      (dict(B=256, opt="sgd", lr=0.1, imb="none", post_w=20.0), True),     # known good in the patch run
 "B256_sgd0.1_post50":      (dict(B=256, opt="sgd", lr=0.1, imb="none", post_w=50.0), True),     # new: stronger positive weight (helps alpha=0.1?)
 "B256_sgd0.03_post20":     (dict(B=256, opt="sgd", lr=0.03, imb="none", post_w=20.0), True),    # new: gentler step
 "B512_sgd0.1_post20":      (dict(B=512, opt="sgd", lr=0.1, imb="none", post_w=20.0), True),     # new: slightly larger batch
 "PAPER_B32_adamw_SMOTE":   (dict(B=32, opt="adamw", lr=1e-3, imb="smote", post_w=1.0), False),   # SMOTE is outside the accountant -> DP-INVALID (shown for comparison only)
}
if PROFILE == "smoke": CANDS = {k: CANDS[k] for k in ["B256_sgd0.1_post20", "B256_sgd0.1_post50", "PAPER_B32_adamw_SMOTE"]}
jobs = [(lambda n=n, c=c: dict(run_fl("fraud", FD, "mlp", 0.3, 42, dict(name="sel_" + n, mode="dp", eps=2.0, epochs=1, **c[0]), P["sel_rounds"]), cand=n, dp_valid=c[1]))
        for n, c in CANDS.items()]
run_grid("select", jobs, P["cap"]["sel"], "G3")
SELD = pd.DataFrame([r for r in RESULTS["select"] if r.get("arm") != "FAILED"])
if len(SELD): SELD.to_csv(os.path.join(OUT, "tables", "G3_dp_config_selection.csv"), index=False)
ok = SELD[SELD.dp_valid == True].sort_values("val_auprc", ascending=False) if len(SELD) else SELD
if len(ok):
    bestn = ok.iloc[0]["cand"]; SEL = dict(CANDS[bestn][0]); SEL_VAL = float(ok.iloc[0]["val_auprc"]); SEL_OK = SEL_VAL > 10 * FD["yva"].mean() and float(ok.iloc[0]["val_auroc"]) > 0.6
else:
    bestn = "fallback_B256_sgd0.1_post20"; SEL = dict(B=256, opt="sgd", lr=0.1, imb="none", post_w=20.0); SEL_VAL = float("nan"); SEL_OK = False
log(f"selected DP-valid fraud config = {bestn} {SEL} | validation AUPRC {SEL_VAL:.4f} vs prevalence {FD['yva'].mean():.4f} -> {'DP TRAINS' if SEL_OK else 'DP DID NOT PASS THE SANITY GATE (reported as such)'}")
if len(SELD): print(SELD[[c for c in ["cand", "dp_valid", "val_auprc", "val_auroc", "auprc", "auroc", "sigma_max"] if c in SELD]].round(4).to_string(index=False))
def Fsel(name, mode, **kw): d = dict(name=name, mode=mode, epochs=1, **SEL); d.update(kw); return d
def Fmatched(name="nodp_matched", **kw): d = dict(name=name, mode="nodp", epochs=1, B=SEL["B"], opt=SEL["opt"], lr=SEL["lr"], imb="pw", post_w=1.0); d.update(kw); return d   # same B/opt as the DP arm, no clipping, loss-weighted

# =====================================================================================================
#  G0  BASELINES: centralized + local-only (no aggregation)
# =====================================================================================================
log("=== G0: centralized and local-only baselines ===")
jobs = []
for s in S5:
    for t in TASKS:
        B, op, lr = (256, "adamw", 1e-3) if t == "fraud" else (128, "adamw", 1e-3)
        jobs.append(lambda s=s, t=t, B=B, op=op, lr=lr: run_central(t, DATA[t], MODEL[t], s, P["central_epochs"], B, op, lr))
        for a in AL_ALL:
            jobs.append(lambda s=s, t=t, a=a: run_local_only(t, DATA[t], MODEL[t], a, s, ROUNDS[t], 256 if t == "fraud" else CB, "adamw", 1e-3))
run_grid("baselines", jobs, P["cap"]["base"], "G0")

# =====================================================================================================
#  G1  FedAvg vs FedProx, alpha sweep, per-round curves + measured communication
# =====================================================================================================
log("=== G1: FedAvg vs FedProx x alpha ===")
jobs = []
for s in S5:
    for t in TASKS:
        for a in AL_ALL:
            for mu in [0.0, 0.01, 0.1]:
                nm = "fedavg" if mu == 0 else f"fedprox_mu{mu}"
                jobs.append(lambda s=s, t=t, a=a, mu=mu, nm=nm: run_fl(t, DATA[t], MODEL[t], a, s, std_arm(t, nm, mu=mu), ROUNDS[t], curve=True))
run_grid("fedx", jobs, P["cap"]["fedx"], "G1")

# =====================================================================================================
#  CURVES  per-round curves for plot 1 and the convergence-round table (the G1 curves were lost with the old session)
# =====================================================================================================
log("=== CURVES: per-round FedAvg / FedProx curves, 2 seeds ===")
jobs = []
for s in S5[:2]:
    for t in TASKS:
        for a in AL_ALL:
            for mu in [0.0, 0.1]:
                nm = "fedavg" if mu == 0 else f"fedprox_mu{mu}"
                jobs.append(lambda s=s, t=t, a=a, mu=mu, nm=nm: run_fl(t, DATA[t], MODEL[t], a, s, std_arm(t, nm, mu=mu), ROUNDS[t], curve=True))
run_grid("curves", jobs, P["cap"]["curves"], "CURVES")

# =====================================================================================================
#  G6  TOP-K COMPRESSION with MEASURED bytes
# =====================================================================================================
log("=== G6: Top-K compression (measured MB) ===")
jobs = []
for s in SD:
    for t in TASKS:
        arms = [("nodp", std_arm(t, "nodp"))] + ([("dp_eps2.0", Fsel("dp_eps2.0", "dp", eps=2.0))] if t == "fraud" else [])
        for armn, arm in arms:
            for ratio in P["comp_ratios"]:
                for ef in ([False] if ratio >= 1.0 else [False, True]):
                    jobs.append(lambda s=s, t=t, arm=arm, ratio=ratio, ef=ef: run_fl(t, DATA[t], MODEL[t], 0.3 if t == "fraud" else 0.5, s, arm,
                                                                                 P["comp_rounds"] if t == "fraud" else P["cifar_rounds"], comp=dict(ratio=ratio, ef=ef), curve=True))
run_grid("compression", jobs, P["cap"]["comp"], "G6")

# =====================================================================================================
#  G7  BREAKPOINTS + GRACEFUL FAILURE (early stop / LR halving / divergence log)
# =====================================================================================================
log("=== G7: breakpoints (alpha < 0.05 ?  sigma > 0.15 ?) with and without the guard ===")
jobs = []
for s in SD:
    for t in TASKS:
        for a in P["brk_alphas"]:
            for gd in [False, True]:
                jobs.append(lambda s=s, t=t, a=a, gd=gd: dict(run_fl(t, DATA[t], MODEL[t], a, s, std_arm(t, "brk_alpha_" + ("guard" if gd else "noguard")), ROUNDS[t], guard=gd, curve=True), brk="alpha"))
    for sg in P["brk_sigmas"]:
        for gd in [False, True]:
            jobs.append(lambda s=s, sg=sg, gd=gd: dict(run_fl("fraud", FD, "mlp", 0.3, s, Fsel("brk_sigma_" + ("guard" if gd else "noguard"), "dp", sigma_fixed=sg, eps=np.nan), P["byz_rounds"], guard=gd, curve=True), brk="sigma"))
run_grid("breakpoints", jobs, P["cap"]["brk"], "G7")
def md(df, cols=None, nd=3):
    if df is None or len(df) == 0: return "_(no data)_\n"
    df = df[cols] if cols else df
    f = lambda v: f"{v:.{nd}g}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("" if (isinstance(v, float) and np.isnan(v)) else str(v))
    return "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join(["---"] * len(df.columns)) + "|\n" + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)) + "\n"

# =====================================================================================================
#  G5  BYZANTINE ATTACKS x AGGREGATORS (No-DP and DP) + Krum wrong-f
# =====================================================================================================
log("=== G5: Byzantine ===")
jobs = []
for s in SD:
    for armn, arm in [("nodp", Fstd("nodp")), ("dp_eps2.0", Fsel("dp_eps2.0", "dp", eps=2.0))]:
        for atk in P["byz_attacks"]:
            for agg in P["byz_aggs"]:
                jobs.append(lambda s=s, arm=arm, atk=atk, agg=agg: run_fl("fraud", FD, "mlp", 0.3, s, arm, P["byz_rounds"], byz=dict(attack=atk, agg=agg, f=BYZ_F)))
    for agg in ["krum", "multikrum"]:
        for fa in [0, 1, 3]:
            jobs.append(lambda s=s, agg=agg, fa=fa: run_fl("fraud", FD, "mlp", 0.3, s, Fstd("nodp"), P["byz_rounds"], byz=dict(attack="signflip", agg=agg, f=3), f_assumed=fa))
run_grid("byzantine", jobs, P["cap"]["byz"], "G5")

# =====================================================================================================
#  G4  PRIVACY-UTILITY CURVE: eps sweep x alpha   (fraud with the VALIDATION-selected DP config; CIFAR with AdamW and SGD)
# =====================================================================================================
log("=== G4: epsilon sweep x alpha ===")
jobs = []
for s in SD:
    for a in AL_ALL:
        jobs.append(lambda s=s, a=a: run_fl("fraud", FD, "mlp", a, s, Fmatched(), DPR["fraud"]))
        jobs.append(lambda s=s, a=a: run_fl("fraud", FD, "mlp", a, s, Fsel("clip", "clip"), DPR["fraud"]))
        for e in P["eps_fraud"]:
            jobs.append(lambda s=s, a=a, e=e: run_fl("fraud", FD, "mlp", a, s, Fsel(f"dp_eps{e}", "dp", eps=e), DPR["fraud"]))
run_grid("eps_fraud", jobs, P["cap"]["epsf"], "G4-fraud")
if CD is not None:
    jobs = []
    for s in SD:
        for a in AL_SUB:
            for (op, lr) in P["cifar_opts"]:
                jobs.append(lambda s=s, a=a, op=op, lr=lr: run_fl("cifar", CD, "smallcnn", a, s, Cstd(f"nodp_{op}", "nodp", op, lr), DPR["cifar"]))
                jobs.append(lambda s=s, a=a, op=op, lr=lr: run_fl("cifar", CD, "smallcnn", a, s, Cstd(f"clip_{op}", "clip", op, lr), DPR["cifar"]))
                for e in P["cifar_eps"]:
                    jobs.append(lambda s=s, a=a, op=op, lr=lr, e=e: run_fl("cifar", CD, "smallcnn", a, s, Cstd(f"dp_eps{e}_{op}", "dp", op, lr, eps=e), DPR["cifar"]))
    run_grid("eps_cifar", jobs, P["cap"]["epsc"], "G4-cifar")
else: STATUS["eps_cifar"] = dict(planned=0, completed=0, truncated=False)

# =====================================================================================================
#  G2  LOCAL-EPOCHS ABLATION (E = 1 / 5 / 20) x non-IID, FedAvg vs FedProx; DP for small E
# =====================================================================================================
log("=== G2: local epochs E x alpha ===")
jobs = []
for s in SD:
    for t in TASKS:
        for a in AL_SUB:
            for E in P["E_list"]:
                for mu in [0.0, 0.1]:
                    jobs.append(lambda s=s, t=t, a=a, E=E, mu=mu: run_fl(t, DATA[t], MODEL[t], a, s, std_arm(t, f"E{E}_" + ("fedavg" if mu == 0 else "fedprox0.1"), epochs=E, mu=mu), P["eabl_rounds"]))
    for a in AL_SUB:
        for E in P["E_dp"]:
            jobs.append(lambda s=s, a=a, E=E: run_fl("fraud", FD, "mlp", a, s, Fsel(f"E{E}_dp_eps2.0", "dp", eps=2.0, epochs=E), P["eabl_rounds"]))
run_grid("eabl", jobs, P["cap"]["eabl"], "G2")

# =====================================================================================================
#  G8  EXTRAS: determinism check, test-set bootstrap CIs, Ray timing (optional)
# =====================================================================================================
log("=== G8: determinism, bootstrap CIs, Ray timing ===")
EXTRA = {}
try:
    r1 = run_fl("fraud", FD, "mlp", 0.3, 42, Fstd("det"), 2); r2 = run_fl("fraud", FD, "mlp", 0.3, 42, Fstd("det"), 2)
    EXTRA["determinism"] = dict(auprc_run1=r1["auprc"], auprc_run2=r2["auprc"], abs_diff=abs(r1["auprc"] - r2["auprc"]), auroc_abs_diff=abs(r1["auroc"] - r2["auroc"]),
                                note="same seed, same GPU, two runs. Nonzero => GPU non-determinism; figures reproduce only within this tolerance")
except Exception as e: EXTRA["determinism"] = dict(error=str(e)[:200])
BOOT = []
try:
    jobs = []
    for a in [0.1, None]:
        jobs += [lambda a=a: dict(run_fl("fraud", FD, "mlp", a, 42, Fmatched("nodp_matched"), DPR["fraud"], keep_scores=True), k="nodp"),
                 lambda a=a: dict(run_fl("fraud", FD, "mlp", a, 42, Fsel("dp_eps2.0", "dp", eps=2.0), DPR["fraud"], keep_scores=True), k="dp2"),
                 lambda a=a: dict(run_fl("fraud", FD, "mlp", a, 42, Fsel("dp_eps0.5", "dp", eps=0.5), DPR["fraud"], keep_scores=True), k="dp05")]
    run_grid("bootstrap_runs", jobs, 0.5, "G8-boot")
    rng = np.random.RandomState(0); B_ = 1000 if PROFILE != "smoke" else 100
    for a in [0.1, "iid"]:
        rs = {r["k"]: r for r in RESULTS["bootstrap_runs"] if r.get("arm") != "FAILED" and r["alpha"] == a}
        if len(rs) < 3: continue
        yt = SCORES[rs["nodp"]["run_id"]][1]; sc = {k: SCORES[rs[k]["run_id"]][0] for k in rs}
        pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]; vals = {k: [] for k in sc}
        for _ in range(B_):
            ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])           # stratified bootstrap of the test set
            for k in sc: vals[k].append(average_precision_score(yt[ii], sc[k][ii]))
        v = {k: np.array(x) for k, x in vals.items()}
        for k in sc: BOOT.append(dict(alpha=a, model=k, auprc=float(average_precision_score(yt, sc[k])), ci95_lo=float(np.percentile(v[k], 2.5)), ci95_hi=float(np.percentile(v[k], 97.5))))
        d = v["dp2"] - v["dp05"]; BOOT.append(dict(alpha=a, model="DELTA eps2 - eps0.5", auprc=float(d.mean()), ci95_lo=float(np.percentile(d, 2.5)), ci95_hi=float(np.percentile(d, 97.5))))
        d = v["nodp"] - v["dp2"]; BOOT.append(dict(alpha=a, model="DELTA nodp - eps2", auprc=float(d.mean()), ci95_lo=float(np.percentile(d, 2.5)), ci95_hi=float(np.percentile(d, 97.5))))
except Exception as e: log("bootstrap skipped:", type(e).__name__, str(e)[:120])
pd.DataFrame(BOOT).to_csv(os.path.join(OUT, "tables", "G8_bootstrap_ci_testset.csv"), index=False)

def ray_demo():
    try:
        try: import ray
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ray"], check=False); import ray
        ncpu = max(1, min(os.cpu_count() or 1, 8)); ray.init(num_cpus=ncpu, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR")
        parts = get_parts(FD["ytr_np"], 0.3, 42, 200); Xn = FD["Xtr"].cpu().numpy(); yn = FD["ytr_np"].astype(np.float32); nf = Xn.shape[1]
        def _train(X, y, w0, seed):
            torch.set_num_threads(1); torch.manual_seed(seed); m = MLP(nf); vector_to_parameters(torch.tensor(w0), m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3); Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
            for i in range(0, len(Xt), 256):
                l = F.binary_cross_entropy_with_logits(m(Xt[i:i + 256]).reshape(-1), yt[i:i + 256]); opt.zero_grad(); l.backward(); opt.step()
            return (parameters_to_vector(m.parameters()).detach().numpy() - w0)
        w0 = parameters_to_vector(MLP(nf).parameters()).detach().numpy().copy(); R = 3
        t = time.time()
        for r in range(R): _ = [_train(Xn[p], yn[p], w0, r * 100 + k) for k, p in enumerate(parts)]
        t_ser = time.time() - t
        rt = ray.remote(_train); t = time.time()
        for r in range(R): ray.get([rt.remote(Xn[p], yn[p], w0, r * 100 + k) for k, p in enumerate(parts)])
        t_par = time.time() - t; ray.shutdown()
        return dict(cpus=ncpu, rounds=R, clients=len(parts), serial_s=round(t_ser, 2), ray_parallel_s=round(t_par, 2), speedup=round(t_ser / max(t_par, 1e-9), 2),
                    note="CPU-only toy timing of the fraud MLP on ONE machine (ray.init local). It is NOT a Dockerized multi-node cluster and not the GPU training used elsewhere.")
    except Exception as e: return dict(skipped=True, reason=f"{type(e).__name__}: {str(e)[:150]}")
EXTRA["ray"] = ray_demo() if PROFILE != "smoke" else dict(skipped=True, reason="smoke profile")
log("extras:", json.dumps(EXTRA, default=str)[:400])

# =====================================================================================================
#  STATISTICS
# =====================================================================================================
log("=== statistics ===")
ALL = pd.concat([pd.DataFrame(v) for k, v in RESULTS.items() if len(v) and k not in ("bootstrap_runs",)], ignore_index=True, sort=False)
ALL = ALL[ALL.arm != "FAILED"].copy() if "arm" in ALL else ALL
ALL.to_csv(os.path.join(OUT, "raw", "ALL_runs_raw.csv"), index=False)
def tci(x, conf=0.95):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return (float(x.mean()) if n else np.nan, np.nan, np.nan)
    m, sd = x.mean(), x.std(ddof=1); h = stats.t.ppf(0.5 + conf / 2, n - 1) * sd / math.sqrt(n); return m, m - h, m + h
def summarize(df, by, metrics):
    rows = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,); r = dict(zip(by, key)); r["n_seeds"] = g["seed"].nunique()
        for m in metrics:
            if m in g: mean, lo, hi = tci(g[m].values); r[m + "_mean"] = mean; r[m + "_std"] = g[m].std(ddof=1) if len(g) > 1 else np.nan; r[m + "_ci95_lo"] = lo; r[m + "_ci95_hi"] = hi
        rows.append(r)
    return pd.DataFrame(rows)
def holm(p):
    p = np.array(p, float); out = np.full(len(p), np.nan); idx = np.where(~np.isnan(p))[0]; order = idx[np.argsort(p[idx])]; run = 0.0
    for rank, i in enumerate(order): run = max(run, (len(order) - rank) * p[i]); out[i] = min(1.0, run)
    return out
CONTRASTS = []
def paired(df, metric, ca, cb, family, label):
    def sel(c):
        g = df
        for k, v in c.items(): g = g[g[k] == v]
        s = g.set_index("seed")[metric]; return s[~s.index.duplicated(keep="first")]
    a, b = sel(ca), sel(cb); common = a.index.intersection(b.index); a, b = a.loc[common].astype(float), b.loc[common].astype(float); n = len(common)
    row = dict(family=family, contrast=label, metric=metric, test="paired t", n=n, mean_A=a.mean() if n else np.nan, mean_B=b.mean() if n else np.nan)
    if n >= 3:
        d = (a - b).values; m, lo, hi = tci(d); _, p_ = stats.ttest_rel(a, b); row.update(diff_A_minus_B=m, ci95_lo=lo, ci95_hi=hi, p=p_, effect_dz=(m / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan)
    else: row.update(diff_A_minus_B=(a - b).mean() if n else np.nan, p=np.nan, note="n<3: no inference")
    CONTRASTS.append(row)
def welch(xa, xb, family, label, metric):
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    row = dict(family=family, contrast=label, metric=metric, test="Welch t", n=f"{len(xa)}/{len(xb)}", mean_A=xa.mean() if len(xa) else np.nan, mean_B=xb.mean() if len(xb) else np.nan)
    if len(xa) >= 3 and len(xb) >= 3:
        _, p_ = stats.ttest_ind(xa, xb, equal_var=False); row.update(diff_A_minus_B=xa.mean() - xb.mean(), p=p_)
    else: row.update(diff_A_minus_B=(xa.mean() - xb.mean()) if len(xa) and len(xb) else np.nan, p=np.nan, note="n<3: no inference")
    CONTRASTS.append(row)

def mwu(df, metric, ca, cb, family, label):
    def vals(c):
        g = df
        for k, v in c.items(): g = g[g[k] == v]
        return g[metric].astype(float).values
    a, b = vals(ca), vals(cb); row = dict(family=family, contrast=label, metric=metric, test="Mann-Whitney U (exact if possible)", n=f"{len(a)}/{len(b)}", mean_A=a.mean() if len(a) else np.nan, mean_B=b.mean() if len(b) else np.nan)
    if len(a) >= 3 and len(b) >= 3:
        try: _, p_ = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact" if len(a) + len(b) <= 16 else "auto")
        except Exception: _, p_ = stats.mannwhitneyu(a, b, alternative="two-sided")
        row.update(diff_A_minus_B=a.mean() - b.mean(), p=p_, note=f"with n={len(a)} vs {len(b)} the smallest attainable two-sided p is {2 / math.comb(len(a) + len(b), len(a)):.4f}")
    else: row.update(diff_A_minus_B=(a.mean() - b.mean()) if len(a) and len(b) else np.nan, p=np.nan, note="n<3: no inference")
    CONTRASTS.append(row)
def wilc(df, metric, ca, cb, family, label):
    def sel(c):
        g = df
        for k, v in c.items(): g = g[g[k] == v]
        s = g.set_index("seed")[metric]; return s[~s.index.duplicated(keep="first")]
    a, b = sel(ca), sel(cb); common = a.index.intersection(b.index); n = len(common)
    row = dict(family=family, contrast=label, metric=metric, test="Wilcoxon signed-rank (exact)", n=n)
    if n >= 4 and not np.allclose(a.loc[common].values, b.loc[common].values):
        _, p_ = stats.wilcoxon(a.loc[common].astype(float), b.loc[common].astype(float), method="exact"); row.update(mean_A=a.loc[common].mean(), mean_B=b.loc[common].mean(), diff_A_minus_B=(a.loc[common] - b.loc[common]).mean(), p=p_, note=f"smallest attainable p with n={n} is {2 / 2 ** n:.4f}")
    else: row.update(p=np.nan, note="n<4 or identical: no inference")
    CONTRASTS.append(row)
def sub(block, **cond):
    if block not in ALL.get("block", pd.Series(dtype=object)).values: return pd.DataFrame()
    g = ALL[ALL.block == block]
    for k, v in cond.items(): g = g[g[k] == v]
    return g
def pm(task): return primary(task)

BASE = sub("baselines"); FX = sub("fedx"); EA = sub("eabl"); EF = sub("eps_fraud"); EC = sub("eps_cifar"); BZ = sub("byzantine"); CP = sub("compression"); BK = sub("breakpoints")
if len(BK): BK = BK.copy(); BK["diverged"] = BK["diverged"].astype(float)
# ---- FL vs centralized, FL vs local-only, FedProx vs FedAvg
for t in TASKS:
    m = pm(t); cen = BASE[(BASE.task == t) & (BASE.arm == "centralized")] if len(BASE) else pd.DataFrame(); lo = BASE[(BASE.task == t) & (BASE.arm == "local_only")] if len(BASE) else pd.DataFrame()
    for a in AL_ALL:
        al = "iid" if a is None else a; fa = FX[(FX.task == t) & (FX.alpha == al) & (FX.arm == "fedavg")] if len(FX) else pd.DataFrame()
        if len(fa) and len(cen):
            cc = pd.concat([fa.assign(grp="fl"), cen.assign(grp="central")]); fam = f"G1 {t} alpha={al} vs centralized"
            paired(cc, m, dict(grp="fl"), dict(grp="central"), fam, "FedAvg (No-DP) vs centralized"); wilc(cc, m, dict(grp="fl"), dict(grp="central"), fam, "FedAvg (No-DP) vs centralized")
        if len(fa) and len(lo):
            cc = pd.concat([fa.assign(grp="fl"), lo[lo.alpha == al].assign(grp="local")]); paired(cc, m, dict(grp="fl"), dict(grp="local"), f"G0 {t} alpha={al}", "FedAvg vs local-only (is federation worth it?)")
        for mu in [0.01, 0.1]:
            fp = FX[(FX.task == t) & (FX.alpha == al) & (FX.arm == f"fedprox_mu{mu}")] if len(FX) else pd.DataFrame()
            if len(fa) and len(fp): paired(pd.concat([fa, fp]), m, dict(arm=f"fedprox_mu{mu}"), dict(arm="fedavg"), f"G1 {t} alpha={al}", f"FedProx mu={mu} vs FedAvg")
# ---- local-epochs ablation
if len(EA):
    for t in TASKS:
        m = pm(t)
        for a in AL_SUB:
            al = "iid" if a is None else a; g = EA[(EA.task == t) & (EA.alpha == al)]
            for E in [e for e in P["E_list"] if e != 1]:
                paired(g, m, dict(arm=f"E{E}_fedavg"), dict(arm="E1_fedavg"), f"G2 {t} alpha={al}", f"E={E} vs E=1 (FedAvg)")
                paired(g, m, dict(arm=f"E{E}_fedprox0.1"), dict(arm=f"E{E}_fedavg"), f"G2 {t} alpha={al}", f"E={E}: FedProx 0.1 vs FedAvg")
# ---- eps sweep
if len(EF):
    for a in AL_ALL:
        al = "iid" if a is None else a; g = EF[EF.alpha == al]
        for e in P["eps_fraud"]:
            paired(g, "auprc", dict(arm=f"dp_eps{e}"), dict(arm="nodp_matched"), f"G4 fraud alpha={al}", f"DP eps={e} vs matched No-DP  [clean DP cost]")
            paired(g, "auprc", dict(arm=f"dp_eps{e}"), dict(arm="clip"), f"G4 fraud alpha={al}", f"DP eps={e} vs clip-only  [effect of noise]")
        if 0.5 in P["eps_fraud"] and 2.0 in P["eps_fraud"]:
            mwu(g, "auprc", dict(arm="dp_eps2.0"), dict(arm="dp_eps0.5"), f"G4 fraud alpha={al}", "eps=2 vs eps=0.5 (Mann-Whitney)"); paired(g, "auprc", dict(arm="dp_eps2.0"), dict(arm="dp_eps0.5"), f"G4 fraud alpha={al}", "eps=2 vs eps=0.5 (paired t)")
    def cost_vec(al, e, m="auprc"):
        g = EF[EF.alpha == al]; a_ = g[g.arm == "nodp_matched"].set_index("seed")[m]; b_ = g[g.arm == f"dp_eps{e}"].set_index("seed")[m]; c_ = a_.index.intersection(b_.index); return (a_.loc[c_] - b_.loc[c_]).values
    for e in [x for x in P["eps_fraud"] if x in (2.0, 5.0, 0.5)]:
        for a in [x for x in AL_ALL if x is not None]: welch(cost_vec(a, e), cost_vec("iid", e), f"G4 interaction eps={e}", f"fraud DP cost at alpha={a} vs IID [skew x DP]", "auprc")
if len(EC):
    for (op, lr) in P["cifar_opts"]:
        for a in AL_SUB:
            al = "iid" if a is None else a; g = EC[EC.alpha == al]
            for e in P["cifar_eps"]:
                paired(g, "acc", dict(arm=f"dp_eps{e}_{op}"), dict(arm=f"clip_{op}"), f"G4 cifar alpha={al} {op}", f"DP eps={e} vs clip-only")
                paired(g, "acc", dict(arm=f"dp_eps{e}_{op}"), dict(arm=f"nodp_{op}"), f"G4 cifar alpha={al} {op}", f"DP eps={e} vs No-DP")
# ---- Byzantine / compression / breakpoints
if len(BZ):
    bz2 = BZ[(BZ.f_true.isin([0, BYZ_F])) & (BZ.f_assumed.isin([0, BYZ_F]))]
    for armn in bz2.arm.unique():
        for atk in P["byz_attacks"]:
            for agg in [x for x in P["byz_aggs"] if x != "mean"]: paired(bz2[(bz2.arm == armn) & (bz2.attack == atk)], "auprc", dict(aggregator=agg), dict(aggregator="mean"), f"G5 {armn} attack={atk}", f"{agg} vs mean [AUPRC]")
if len(CP):
    for t in TASKS:
        for armn in CP[CP.task == t].arm.unique():
            g = CP[(CP.task == t) & (CP.arm == armn)]
            for ratio in [r for r in P["comp_ratios"] if r < 1]:
                for ef in [False, True]: paired(g, pm(t), dict(topk_ratio=ratio, error_feedback=ef), dict(topk_ratio=1.0, error_feedback=False), f"G6 {t} {armn}", f"Top-K {ratio:.0%} (EF={ef}) vs dense")
CT = pd.DataFrame(CONTRASTS)
if len(CT):
    CT["p_holm_within_family"] = np.nan
    for fam, idx in CT.groupby("family").groups.items(): CT.loc[idx, "p_holm_within_family"] = holm(CT.loc[idx, "p"].values)
    CT["significant_after_holm_alpha0.05"] = CT["p_holm_within_family"] < 0.05
CT.to_csv(os.path.join(OUT, "tables", "STATISTICAL_CONTRASTS.csv"), index=False)

def S(df, by, mets): return summarize(df, by, mets) if len(df) else pd.DataFrame()
T_BASE = S(BASE, ["task", "arm", "alpha"], ["primary", "auroc", "acc"])
T_FX = S(FX, ["task", "alpha", "arm"], ["primary", "comm_up_MB_per_client_round", "comm_up_MB_per_client_total"])
T_EA = S(EA, ["task", "alpha", "arm"], ["primary"])
T_EF = S(EF, ["alpha", "arm"], ["auprc", "auroc", "f1_valthr", "eps_max_achieved"])
T_EC = S(EC, ["alpha", "arm"], ["acc", "eps_max_achieved"])
T_BZ = S(BZ[(BZ.f_true.isin([0, BYZ_F])) & (BZ.f_assumed.isin([0, BYZ_F]))] if len(BZ) else BZ, ["arm", "attack", "aggregator"], ["auprc", "auroc", "mal_selected_frac"])
T_SENS = S(BZ[BZ.f_true == 3] if len(BZ) else BZ, ["aggregator", "f_true", "f_assumed"], ["auprc", "mal_selected_frac"])
T_CP = S(CP, ["task", "arm", "topk_ratio", "error_feedback"], ["primary", "comm_up_MB_per_client_round", "comm_up_MB_per_client_total"])
T_BK = S(BK, ["brk", "task", "arm", "alpha", "sigma_fixed"], ["primary", "diverged", "nonfinite_events", "lr_reductions", "rounds_run"])
for nm, d in [("G0_baselines", T_BASE), ("G1_fedavg_fedprox", T_FX), ("G2_local_epochs", T_EA), ("G4_eps_fraud", T_EF), ("G4_eps_cifar", T_EC), ("G5_byzantine", T_BZ), ("G5_krum_wrong_f", T_SENS), ("G6_compression", T_CP), ("G7_breakpoints", T_BK)]:
    d.to_csv(os.path.join(OUT, "tables", nm + ".csv"), index=False)

# ---- convergence rounds (first round the global model reaches 90% of the centralized reference; NaN = never within the budget)
CONV = []
for rid, c in CURVES.items():
    mt = c["meta"]
    if mt["arm"] in ("fedavg", "fedprox_mu0.01", "fedprox_mu0.1") and mt["task"] in TASKS and len(BASE):
        ref = BASE[(BASE.task == mt["task"]) & (BASE.arm == "centralized")]["primary"].mean()
        if np.isfinite(ref):
            hit = [i + 1 for i, v in enumerate(c["metric"]) if v >= 0.9 * ref]
            CONV.append(dict(task=mt["task"], alpha=mt["alpha"], arm=mt["arm"], seed=mt["seed"], target=0.9 * ref, rounds_to_target=(hit[0] if hit else np.nan)))
T_CONV = pd.DataFrame(CONV)
if len(T_CONV): T_CONV.groupby(["task", "alpha", "arm"]).agg(n=("seed", "size"), reached=("rounds_to_target", lambda x: int(x.notna().sum())), median_rounds=("rounds_to_target", "median"), target=("target", "mean")).reset_index().to_csv(os.path.join(OUT, "tables", "G1_convergence_rounds.csv"), index=False)

# ---- blueprint "steepening" check, WITH the floor test
STEEP = []
if len(T_EF):
    chance = float(FD["yte"].mean())
    for e in P["eps_fraud"]:
        row = dict(eps=e)
        for a in AL_ALL:
            al = "iid" if a is None else a
            base = T_EF[(T_EF.alpha == al) & (T_EF.arm == "nodp_matched")]["auprc_mean"]; dp = T_EF[(T_EF.alpha == al) & (T_EF.arm == f"dp_eps{e}")]["auprc_mean"]
            if len(base) and len(dp): row[f"cost_alpha={al}"] = float(base.values[0] - dp.values[0]); row[f"dp_auprc_alpha={al}"] = float(dp.values[0])
        STEEP.append(row)
T_STEEP = pd.DataFrame(STEEP); T_STEEP.to_csv(os.path.join(OUT, "tables", "G4_dp_cost_vs_alpha_fraud.csv"), index=False)

# =====================================================================================================
#  FIGURES  (results/fl_dp_curves/ : 4 mandatory + extras)
# =====================================================================================================
log("=== figures ===")
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 9, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3})
FIG = os.path.join(OUT, "results", "fl_dp_curves")
def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(FIG, name)); fig.savefig(os.path.join(OUT, "figures", name)); plt.close(fig)
AL_LAB = lambda a: "IID" if a is None or a == "iid" else f"alpha={a}"
def cen_ref(t): return float(BASE[(BASE.task == t) & (BASE.arm == "centralized")]["primary"].mean()) if len(BASE) and ((BASE.task == t) & (BASE.arm == "centralized")).any() else np.nan
# 1. accuracy vs rounds
try:
    fig, axs = plt.subplots(1, len(TASKS), figsize=(6 * len(TASKS), 4), squeeze=False)
    for ax, t in zip(axs[0], TASKS):
        for a in AL_ALL:
            cs = [c["metric"] for c in CURVES.values() if c["meta"]["task"] == t and c["meta"]["arm"] == "fedavg" and c["meta"]["alpha"] == ("iid" if a is None else a) and c["meta"]["topk_ratio"] == 1.0 and not c["meta"]["error_feedback"]]
            if cs:
                L = min(len(x) for x in cs); M = np.array([x[:L] for x in cs]); ax.plot(range(1, L + 1), M.mean(0), label=AL_LAB(a)); ax.fill_between(range(1, L + 1), M.min(0), M.max(0), alpha=.15)
        r = cen_ref(t)
        if np.isfinite(r): ax.axhline(r, color="k", ls="--", label="centralized")
        ax.set_title(f"{t}: {pm(t)} vs communication rounds (FedAvg, No-DP)"); ax.set_xlabel("round"); ax.set_ylabel(pm(t)); ax.legend(fontsize=7)
    save(fig, "plot1_accuracy_vs_rounds.png")
except Exception as e: log("plot1 skipped:", e); plt.close("all")
# 2. accuracy vs epsilon
try:
    fig, axs = plt.subplots(1, len(TASKS), figsize=(6 * len(TASKS), 4), squeeze=False)
    ax = axs[0][0]
    if len(T_EF):
        for a in AL_ALL:
            al = "iid" if a is None else a; xs, ys, es = [], [], []
            for e in P["eps_fraud"]:
                r = T_EF[(T_EF.alpha == al) & (T_EF.arm == f"dp_eps{e}")]
                if len(r): xs.append(e); ys.append(r.auprc_mean.values[0]); es.append(np.nan_to_num(r.auprc_ci95_hi.values[0] - r.auprc_mean.values[0]))
            if xs: ax.errorbar(xs, ys, yerr=es, marker="o", capsize=2, label=AL_LAB(a))
            b = T_EF[(T_EF.alpha == al) & (T_EF.arm == "nodp_matched")]
            if len(b): ax.axhline(b.auprc_mean.values[0], ls=":", color=ax.lines[-1].get_color() if ax.lines else None, alpha=.6)
        ax.axhline(float(FD["yte"].mean()), color="r", ls="--", label="chance (prevalence)")
    ax.set_xscale("log"); ax.set_xlabel("epsilon (dotted = matched No-DP)"); ax.set_ylabel("test AUPRC"); ax.set_title("fraud: utility vs privacy budget"); ax.legend(fontsize=7)
    if CD is not None and len(T_EC):
        ax = axs[0][1]
        for (op, lr) in P["cifar_opts"]:
            for a in AL_SUB:
                al = "iid" if a is None else a; xs, ys = [], []
                for e in P["cifar_eps"]:
                    r = T_EC[(T_EC.alpha == al) & (T_EC.arm == f"dp_eps{e}_{op}")]
                    if len(r): xs.append(e); ys.append(r.acc_mean.values[0])
                if xs: ax.plot(xs, ys, marker="o", ls="-" if op == "adamw" else "--", label=f"{AL_LAB(a)} {op}")
        ax.axhline(0.1, color="r", ls="--", label="chance"); ax.set_xscale("log"); ax.set_xlabel("epsilon"); ax.set_ylabel("test accuracy"); ax.set_title("CIFAR-10 (small CNN subset)"); ax.legend(fontsize=6)
    save(fig, "plot2_accuracy_vs_epsilon.png")
except Exception as e: log("plot2 skipped:", e); plt.close("all")
# 3. communication cost vs accuracy
try:
    fig, axs = plt.subplots(1, len(TASKS), figsize=(6 * len(TASKS), 4), squeeze=False)
    for ax, t in zip(axs[0], TASKS):
        g = T_CP[T_CP.task == t] if len(T_CP) else T_CP
        for (armn, ef), gg in (g.groupby(["arm", "error_feedback"]) if len(g) else []):
            gg = gg.sort_values("comm_up_MB_per_client_total_mean"); ax.errorbar(gg.comm_up_MB_per_client_total_mean, gg.primary_mean, yerr=np.nan_to_num(gg.primary_ci95_hi - gg.primary_mean), marker="o", capsize=2, label=f"{armn} EF={ef}")
        ax.set_xscale("log"); ax.set_xlabel("total upload per client (MB, measured)"); ax.set_ylabel(pm(t)); ax.set_title(f"{t}: communication vs utility (Top-K ratios {P['comp_ratios']})"); ax.legend(fontsize=7)
    save(fig, "plot3_communication_vs_accuracy.png")
except Exception as e: log("plot3 skipped:", e); plt.close("all")
# 4. accuracy vs alpha
try:
    fig, axs = plt.subplots(1, len(TASKS), figsize=(6 * len(TASKS), 4), squeeze=False)
    for ax, t in zip(axs[0], TASKS):
        order = [("iid" if a is None else a) for a in AL_ALL][::-1]; xs = range(len(order))
        for arm, lab in [("fedavg", "FedAvg No-DP"), ("fedprox_mu0.1", "FedProx 0.1 No-DP")]:
            ys = [T_FX[(T_FX.task == t) & (T_FX.alpha == al) & (T_FX.arm == arm)]["primary_mean"].mean() for al in order] if len(T_FX) else []
            ax.plot(list(xs), ys, marker="o", label=lab)
        ls = [T_BASE[(T_BASE.task == t) & (T_BASE.arm == "local_only") & (T_BASE.alpha == al)]["primary_mean"].mean() for al in order] if len(T_BASE) else []
        if ls: ax.plot(list(xs), ls, marker="s", ls="--", label="local-only (no aggregation)")
        if t == "fraud" and len(T_EF) and 2.0 in P["eps_fraud"]:
            ax.plot(list(xs), [T_EF[(T_EF.alpha == al) & (T_EF.arm == "dp_eps2.0")]["auprc_mean"].mean() for al in order], marker="^", label="FL + DP eps=2")
        if t == "cifar" and len(T_EC):
            for (op, lr) in P["cifar_opts"]:
                if 128.0 in P["cifar_eps"]: ax.plot(list(xs[:len(order)]), [T_EC[(T_EC.alpha == al) & (T_EC.arm == f"dp_eps128.0_{op}")]["acc_mean"].mean() if al in [("iid" if a is None else a) for a in AL_SUB] else np.nan for al in order], marker="^", label=f"FL + DP eps=128 {op}")
        r = cen_ref(t)
        if np.isfinite(r): ax.axhline(r, color="k", ls=":", label="centralized")
        ax.set_xticks(list(xs)); ax.set_xticklabels([("IID" if a == "iid" else f"a={a}") for a in order]); ax.set_ylabel(pm(t)); ax.set_title(f"{t}: utility vs Dirichlet alpha"); ax.legend(fontsize=6)
    save(fig, "plot4_accuracy_vs_alpha.png")
except Exception as e: log("plot4 skipped:", e); plt.close("all")
# extras: local epochs, Byzantine, breakpoints
try:
    if len(T_EA):
        fig, axs = plt.subplots(1, len(TASKS), figsize=(6 * len(TASKS), 4), squeeze=False)
        for ax, t in zip(axs[0], TASKS):
            for a in AL_SUB:
                al = "iid" if a is None else a
                for mu, ls in [("fedavg", "-"), ("fedprox0.1", "--")]:
                    ys = [T_EA[(T_EA.task == t) & (T_EA.alpha == al) & (T_EA.arm == f"E{E}_{mu}")]["primary_mean"].mean() for E in P["E_list"]]; ax.plot(P["E_list"], ys, marker="o", ls=ls, label=f"{AL_LAB(a)} {mu}")
            ax.set_xscale("log"); ax.set_xlabel("local epochs E"); ax.set_ylabel(pm(t)); ax.set_title(f"{t}: local-epochs ablation (No-DP)"); ax.legend(fontsize=6)
        save(fig, "extra_local_epochs.png")
except Exception as e: log("fig E skipped:", e); plt.close("all")
try:
    if len(T_BZ):
        dps = list(T_BZ.arm.unique()); fig, axs = plt.subplots(1, len(dps), figsize=(6.2 * len(dps), 3.8), squeeze=False)
        for ax, dpn in zip(axs[0], dps):
            M = np.full((len(P["byz_aggs"]), len(P["byz_attacks"])), np.nan)
            for i, ag in enumerate(P["byz_aggs"]):
                for j, at in enumerate(P["byz_attacks"]):
                    r = T_BZ[(T_BZ.arm == dpn) & (T_BZ["aggregator"] == ag) & (T_BZ.attack == at)]
                    if len(r): M[i, j] = r.auprc_mean.values[0]
            ax.imshow(M, vmin=0, vmax=max(0.01, np.nanmax(M)) if np.isfinite(M).any() else 1, cmap="viridis", aspect="auto"); ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(P["byz_attacks"]); ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(P["byz_aggs"])
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
            ax.set_title(f"{dpn}: test AUPRC (f={BYZ_F}/10)"); ax.grid(False)
        save(fig, "extra_byzantine_heatmap.png")
except Exception as e: log("fig byz skipped:", e); plt.close("all")
try:
    if len(T_BK):
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        g = T_BK[T_BK.brk == "alpha"]
        for (t, arm), gg in (g.groupby(["task", "arm"]) if len(g) else []): gg = gg.sort_values("alpha"); axs[0].plot([str(x) for x in gg.alpha], gg.primary_mean, marker="o", label=f"{t} {arm.replace('brk_alpha_', '')}")
        axs[0].set_xlabel("alpha"); axs[0].set_ylabel("final metric"); axs[0].set_title("alpha breakpoint (does it diverge < 0.05?)"); axs[0].legend(fontsize=6)
        g = T_BK[T_BK.brk == "sigma"]
        for arm, gg in (g.groupby("arm") if len(g) else []): gg = gg.sort_values("sigma_fixed"); axs[1].plot(gg.sigma_fixed, gg.primary_mean, marker="o", label=arm.replace("brk_sigma_", ""))
        axs[1].set_xscale("log"); axs[1].set_xlabel("fixed noise multiplier sigma"); axs[1].set_ylabel("test AUPRC"); axs[1].set_title("sigma breakpoint (blueprint: explodes > 0.15?)"); axs[1].legend(fontsize=6)
        save(fig, "extra_breakpoints.png")
except Exception as e: log("fig brk skipped:", e); plt.close("all")

# =====================================================================================================
#  ARTIFACTS  (named exactly as in the blueprint where they exist)
# =====================================================================================================
log("=== artifacts ===")
BASE.to_csv(os.path.join(OUT, "baseline_centralized.csv"), index=False)
ALL[~ALL.arm.isin(["centralized"])].to_csv(os.path.join(OUT, "ab_fl_dp_results.csv"), index=False)
# measured communication
CT_J = []
if len(CP):
    for (t, ratio, ef), g in CP.groupby(["task", "topk_ratio", "error_feedback"]):
        CT_J.append(dict(task=t, model=MODEL[t], n_params=int(g.n_params.iloc[0]), topk_ratio=float(ratio), error_feedback=bool(ef), upload_MB_per_client_per_round_measured=float(g.comm_up_MB_per_client_round.mean()),
                         download_MB_per_client_per_round=float(g.comm_down_MB_per_client_round.mean()), total_upload_MB_per_client_over_run=float(g.comm_up_MB_per_client_total.mean()), rounds=int(g.rounds.iloc[0]), n_runs=int(len(g)),
                         meets_blueprint_target_lt_2MB=bool(g.comm_up_MB_per_client_round.mean() < 2.0)))
RN = 4903242
calc = dict(model="ResNet-10 GroupNorm (the paper's CIFAR model)", n_params=RN, basis="CALCULATED, NOT MEASURED: dense = 4 bytes x params; Top-K = k x (4 B value + 4 B int32 index)",
            dense_MB=round(4 * RN / 1e6, 3), topk_10pct_MB=round(min(4 * RN, 8 * int(0.1 * RN)) / 1e6, 3), topk_1pct_MB=round(8 * int(0.01 * RN) / 1e6, 3), meets_lt_2MB_dense=(4 * RN / 1e6) < 2.0)
json.dump(dict(measured=CT_J, calculated_only=calc, note="measured = counted from the update tensors actually produced in this run (non-zero entries); download is the dense global model"), open(os.path.join(OUT, "comm_cost_table.json"), "w"), indent=2)
json.dump({str(k): v for k, v in CURVES.items()}, open(os.path.join(OUT, "logs", "comm_trace.json"), "w"), default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
# config
cfg = dict(profile=PROFILE, constants=dict(n_clients=N_CLIENTS, delta=DELTA, clip_norm=CLIP_C, weight_decay=WD, fraud_pos_weight=POS_WEIGHT, byz_f=BYZ_F, attack_strength=ATTACK_STRENGTH, smote_ratio=SMOTE_RATIO,
           cifar_batch=CB, fraud_standard_batch=256, fraud_dp_selected=SEL, fraud_dp_selected_name=bestn),
           parameters={k: v for k, v in P.items() if k != "cap"}, time_caps_hours=P["cap"], overrides={})
with open(os.path.join(OUT, "configs", "fl_sweep.yaml"), "w") as fh:
    fh.write("# Written by the cell. JSON is valid YAML. Put values under `overrides:` to change a run (then FL_USE_YAML=1 make run-all).\n" + json.dumps(cfg, indent=2, default=str) + "\n")
# runner / docker / make
try: src = get_ipython().user_ns["In"][-1]
except Exception:
    try: src = open(__file__).read()
    except Exception: src = None
open(os.path.join(OUT, "fl_runner.py"), "w").write(src if src else "# Could not capture the cell source automatically. Paste the notebook cell here and save as fl_runner.py.\n")
open(os.path.join(OUT, "Makefile"), "w").write("PY=python\nrun-all:\n\tFL_USE_YAML=1 FL_PROFILE=$(PROFILE) $(PY) fl_runner.py\n\t@echo outputs: results/fl_dp_curves/ logs/comm_trace.json\n\nsmoke:\n\tFL_PROFILE=smoke $(PY) fl_runner.py\n\ndocker-build:\n\tdocker build -t fl-dp .\ndocker-run:\n\tdocker run --gpus all -v $$PWD/out:/app/gap_experiments fl-dp\n")
open(os.path.join(OUT, "requirements.txt"), "w").write(f"torch=={torch.__version__.split('+')[0]}\nnumpy\npandas\nscipy\nscikit-learn\nmatplotlib\nimbalanced-learn\npyyaml\nray\n")
open(os.path.join(OUT, "Dockerfile"), "w").write("# WRITTEN BUT NOT BUILT OR TESTED (Kaggle cannot run Docker). A single-node container; not a multi-node Ray cluster.\nFROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nENV FL_PROFILE=standard\nCMD [\"make\", \"run-all\"]\n")

# =====================================================================================================
#  REPORT + PRACTITIONER GUIDE
# =====================================================================================================
def mm(df, col, **cond):
    g = df
    for k, v in cond.items(): g = g[g[k] == v]
    return float(g[col].mean()) if len(g) else np.nan
chk = []
for t in TASKS:
    cen = cen_ref(t)
    if not np.isfinite(cen): continue
    for a in AL_ALL:
        al = "iid" if a is None else a; fl = mm(T_FX, "primary_mean", task=t, alpha=al, arm="fedavg")
        if np.isfinite(fl): chk.append(dict(task=t, check=f"FL No-DP within 3-6% (relative) of centralized, {AL_LAB(a)}", measured=f"FL {fl:.3f} vs central {cen:.3f}: gap {100*(cen-fl)/cen:.1f}% relative", met=bool(100 * (cen - fl) / cen <= 6)))
if len(T_EF):
    nd = lambda al: mm(T_EF, "auprc_mean", alpha=al, arm="nodp_matched")
    for a in AL_ALL:
        al = "iid" if a is None else a
        for e in [x for x in P["eps_fraud"] if x in (0.5, 2.0)]:
            dp = mm(T_EF, "auprc_mean", alpha=al, arm=f"dp_eps{e}")
            if np.isfinite(dp) and np.isfinite(nd(al)) and nd(al) > 0: chk.append(dict(task="fraud", check=f"eps={e} drop < 4% (relative AUPRC), {AL_LAB(a)}", measured=f"{100*(nd(al)-dp)/nd(al):.1f}% relative drop", met=bool((nd(al) - dp) / nd(al) < 0.04)))
if CT_J: chk.append(dict(task="all", check="upload < 2 MB per client per round (measured models)", measured="; ".join(f"{c['task']} ratio {c['topk_ratio']:g}: {c['upload_MB_per_client_per_round_measured']:.3f} MB" for c in CT_J if not c["error_feedback"]), met=bool(all(c["meets_blueprint_target_lt_2MB"] for c in CT_J))))
T_CHK = pd.DataFrame(chk); T_CHK.to_csv(os.path.join(OUT, "tables", "BLUEPRINT_TARGETS_CHECK.csv"), index=False)

guide = ["# DP practitioner guide (auto-generated from THIS run's measured numbers)\n", f"Data: fraud = {DATA_FLAGS['fraud_source']}; CIFAR = {DATA_FLAGS['cifar_source']}.\n",
         "**How to use:** choose epsilon by looking at the measured cost row for the alpha closest to your clients' label skew. Every number below is a mean over the seeds shown in `tables/`; with 2-5 seeds treat differences smaller than the CI as noise.\n"]
if len(T_STEEP):
    guide.append("\n## Fraud: AUPRC lost to DP versus matched No-DP, by epsilon and alpha\n\n" + md(T_STEEP))
    cols_ = [c for c in T_STEEP.columns if c.startswith("cost_alpha")]
    tol = 0.04; rec_ = []
    for c in cols_:
        okk = T_STEEP[T_STEEP[c] <= tol]
        rec_.append(f"- {c.replace('cost_', '')}: smallest swept epsilon with AUPRC loss <= {tol:.2f} (absolute): **{okk.eps.min() if len(okk) else 'none in the sweep'}**")
    guide.append("\nRule applied (stated, not hidden): loss <= 0.04 absolute AUPRC.\n\n" + "\n".join(rec_) + "\n")
guide.append(f"\n## Caveats you must keep\n- Fraud DP configuration was chosen on validation AUPRC and passed the sanity gate: **{SEL_OK}**. If False, no epsilon above is a recommendation.\n- Sample-level DP per client; sigma is per-client calibrated here (true Poisson sampling). The paper's runs used a median-client sigma with fixed batches (approximate).\n- Class weight after clipping raises sensitivity to w*C; noise is scaled accordingly.\n- Hyper-parameter selection on the validation split is not charged to epsilon.\n- SMOTE arms are DP-INVALID (synthetic points built outside the accountant).\n- CIFAR numbers here use a small CNN on a 10k subset and do not represent the paper's ResNet-10.\n- Where the DP result sits at chance, a cost cannot be read as 'DP is gentler under skew' (floor effect).\n")
open(os.path.join(OUT, "dpdp_practitioner_guide.md"), "w").write("\n".join(guide))

verdict = f"Fraud DP config `{bestn}`: validation AUPRC {SEL_VAL:.4f} vs prevalence {FD['yva'].mean():.4f}; sanity gate passed = {SEL_OK}."
rep = [f"# Gap-closer report\n\nProfile **{PROFILE}** | device {dev} | {elapsed_h():.2f} h\n\nData: fraud = **{DATA_FLAGS['fraud_source']}**; CIFAR = **{DATA_FLAGS['cifar_source']}**\n"]
if "SYNTHETIC" in DATA_FLAGS["fraud_source"]: rep.append("\n> **WARNING: synthetic fraud data. Not real results.**\n")
rep.append("\n## Completion status (TRUNCATED = hit its time cap; those cells are incomplete)\n\n" + md(pd.DataFrame([dict(block=k, **v) for k, v in STATUS.items()])))
rep.append(f"\n## Blueprint targets: measured vs target\n\n" + md(T_CHK) + "\n")
rep.append(f"\n## G3 fraud DP configuration (validation only)\n\n{verdict}\n\n" + md(SELD[[c for c in ['cand', 'dp_valid', 'val_auprc', 'val_auroc', 'auprc', 'auroc', 'sigma_max'] if c in SELD]] if len(SELD) else SELD))
rep.append("\n## G0 baselines: centralized and local-only (primary = accuracy for CIFAR, AUPRC for fraud)\n\n" + md(T_BASE[[c for c in ["task", "arm", "alpha", "n_seeds", "primary_mean", "primary_std", "primary_ci95_lo", "primary_ci95_hi"] if c in T_BASE]] if len(T_BASE) else T_BASE))
rep.append("\n## G1 FedAvg vs FedProx\n\n" + md(T_FX[[c for c in ["task", "alpha", "arm", "n_seeds", "primary_mean", "primary_std", "comm_up_MB_per_client_round_mean"] if c in T_FX]] if len(T_FX) else T_FX))
rep.append("\n### Convergence rounds (rounds to reach 90% of the centralized reference; blank = never reached)\n\n" + (md(pd.read_csv(os.path.join(OUT, "tables", "G1_convergence_rounds.csv"))) if len(T_CONV) else "_(no data)_\n"))
rep.append("\n## G2 local epochs\n\n" + md(T_EA[[c for c in ["task", "alpha", "arm", "n_seeds", "primary_mean", "primary_std"] if c in T_EA]] if len(T_EA) else T_EA))
rep.append("\n## G4 privacy-utility (fraud)\n\n" + md(T_EF[[c for c in ["alpha", "arm", "n_seeds", "auprc_mean", "auprc_std", "auroc_mean", "f1_valthr_mean", "eps_max_achieved_mean"] if c in T_EF]] if len(T_EF) else T_EF) + "\nDP cost vs alpha (positive = DP loses AUPRC):\n\n" + md(T_STEEP))
rep.append("\n**Steepening claim check.** The blueprint says the DP cost is ~2.3x larger at alpha=0.1 than IID. Compare the `cost_alpha=0.1` and `cost_alpha=iid` columns above. A smaller cost at alpha=0.1 where DP AUPRC sits near prevalence is a floor effect, not evidence either way.\n")
rep.append("\n## G4 privacy-utility (CIFAR small CNN)\n\n" + md(T_EC[[c for c in ["alpha", "arm", "n_seeds", "acc_mean", "acc_std", "eps_max_achieved_mean"] if c in T_EC]] if len(T_EC) else T_EC))
rep.append(f"\n## G5 Byzantine (f={BYZ_F} of {N_CLIENTS}; strengths {ATTACK_STRENGTH})\n\n" + md(T_BZ) + "\nKrum assumed-f sensitivity (true f=3):\n\n" + md(T_SENS))
rep.append("\n## G6 compression (MEASURED bytes)\n\n" + md(T_CP[[c for c in ["task", "arm", "topk_ratio", "error_feedback", "n_seeds", "primary_mean", "comm_up_MB_per_client_round_mean", "comm_up_MB_per_client_total_mean"] if c in T_CP]] if len(T_CP) else T_CP) + "\nCalculated-only (not measured) for ResNet-10:\n\n```\n" + json.dumps(calc, indent=1) + "\n```\n")
rep.append("\n## G7 breakpoints and the guard\n\n" + md(T_BK) + "\n`diverged` = non-finite update or metric < 0.5 x best for 3 rounds. 'guard' arms restore the best weights, halve the LR, and stop after 3 triggers.\n")
rep.append("\n## G8 extras\n\n```\n" + json.dumps(EXTRA, indent=1, default=str) + "\n```\n\nTest-set bootstrap (stratified, 1000 resamples, seed 42 only):\n\n" + md(pd.DataFrame(BOOT)))
sig = CT[CT["significant_after_holm_alpha0.05"] == True] if len(CT) else CT
rep.append(f"\n## Statistics\n\nContrasts: {len(CT)}; significant after Holm: {len(sig)}. Exact Wilcoxon and Mann-Whitney cannot go below the p stated in each row's note at this n. Seeds fix initialisation/partition draws; they are not independent datasets.\n\n" + md(sig[["family", "contrast", "test", "n", "mean_A", "mean_B", "diff_A_minus_B", "p_holm_within_family"]] if len(sig) else sig))
rep.append("\n## What this cell does NOT do\n- Flower and a Dockerized multi-node Ray cluster were not run (Docker files are written, untested).\n- ResNet-10 is not trained here; CIFAR uses a small CNN subset.\n- Blueprint headline numbers (87.1 / 83.9 / 85.8 / 79.3, p=0.002, 1.8 MB, 47/31/24 rounds, 2.3x) are not assumed; compare with the tables above.\n")
open(os.path.join(OUT, "report.md"), "w").write("\n".join(rep))
json.dump(dict(profile=PROFILE, selected=SEL, selected_name=bestn, selection_ok=SEL_OK, data=DATA_FLAGS, status=STATUS, total_hours=round(elapsed_h(), 3), extras=EXTRA,
               env=dict(python=platform.python_version(), torch=torch.__version__, device=str(dev))), open(os.path.join(OUT, "manifest.json"), "w"), indent=2, default=str)
zp = shutil.make_archive(os.path.join(os.path.dirname(OUT), "gap_experiments_package"), "zip", OUT)
log("DONE. ZIP (download this):", zp)
for k, v in STATUS.items(): print(f"  {k:14s} completed {v['completed']}/{v['planned']} (rows reused from the earlier run: {v.get('resumed_rows', 0)}) {'STILL TRUNCATED' if v['truncated'] else ''}")
print(verdict)
print("\n" + "=" * 100 + "\nFULL REPORT (same text as report.md, printed so it is in the log)\n" + "=" * 100)
print(open(os.path.join(OUT, "report.md")).read())
for _nm, _d in [("BLUEPRINT TARGETS CHECK", T_CHK), ("FRAUD: DP COST vs ALPHA (AUPRC lost vs matched No-DP)", T_STEEP), ("BASELINES (centralized, local-only)", T_BASE),
                ("FEDAVG vs FEDPROX", T_FX), ("LOCAL EPOCHS", T_EA), ("EPS SWEEP fraud", T_EF), ("EPS SWEEP cifar", T_EC), ("BYZANTINE", T_BZ), ("KRUM wrong-f", T_SENS), ("COMPRESSION (measured MB)", T_CP), ("BREAKPOINTS", T_BK)]:
    print(f"\n===== {_nm} ====="); print(_d.round(4).to_string(index=False) if len(_d) else "(no data)")
print("\n===== STATISTICAL CONTRASTS (first 80 rows; full file in tables/STATISTICAL_CONTRASTS.csv) =====")
print(CT.round(4).head(80).to_string(index=False) if len(CT) else "(none)")
print("\n===== COMM COST TABLE (json) ====="); print(open(os.path.join(OUT, "comm_cost_table.json")).read()[:6000])
print("\n===== PRACTITIONER GUIDE ====="); print(open(os.path.join(OUT, "dpdp_practitioner_guide.md")).read())
print("\nOUTPUT FILES:"); [print("  ", os.path.relpath(os.path.join(dp_, f_), OUT)) for dp_, _, fs_ in os.walk(OUT) for f_ in sorted(fs_)]
try:   # also show the figures in the notebook output pane
    from IPython.display import Image, display
    for _f in sorted(glob.glob(os.path.join(FIG, "*.png"))): print(os.path.basename(_f)); display(Image(filename=_f))
except Exception as _e: print("figure display skipped:", _e)

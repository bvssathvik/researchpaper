# =====================================================================================================
#  TARGETED CELL  -  ONE SELF-CONTAINED KAGGLE CELL  (built for a 5-hour GPU quota: hard stop at 3.8 h of work)
#
#  Nothing to upload.  Fraud data comes from the attached Kaggle dataset (or OpenML); CIFAR from the attached dataset you already use.
#  It runs ONLY what the last run left weak, in priority order (a block that hits its time cap is reported as truncated):
#    T0  diagnose why fraud + DP gives AUROC < 0.5 (inverted ranking) at alpha 0.1 / 1.0   (per-round curves, per-client fraud counts)
#    T1  fraud DP at 5 seeds: no-DP vs clip-only vs eps 0.5 / 2 for IID, 0.5, 0.1 (+ 1.0 and 0.3 at 3 seeds)  -> how often does DP collapse?
#    T2  a possible RESCUE: DP + FedProx (the proximal term is a public function of the weights -> NO extra privacy cost)
#    T3  CIFAR FedAvg vs FedProx x alpha (3 seeds)  (the rows missing from the last run)
#    T4  baselines: centralized + local-only (3 seeds)
#    T5  fraud FedAvg vs FedProx x alpha (5 seeds)
#    T6  CIFAR DP with SGD (the setting that works): no-DP / clip / eps 8 / eps 128 x alpha
#  Every block prints its results in the LOG as soon as it ends; the final report, tables, plots and ZIP are printed/saved at the end.
# =====================================================================================================
PROFILE = "standard"
ALLOW_DOWNLOAD = True         # fraud data: Kaggle input or OpenML
CIFAR_DOWNLOAD = False        # keep False: add the CIFAR archive as a Kaggle dataset instead
BUDGET_HOURS = 3.8            # HARD STOP for starting new runs (your quota is 5 h; the report/plots/ZIP need ~5 min after this)
RESUME = False                # this cell does not reuse older CSVs (nothing to upload)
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
OUT = "/kaggle/working/gap_targeted" if os.path.exists("/kaggle/working") else os.path.abspath("gap_targeted")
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
log("cifar:", DATA_FLAGS["cifar_source"] if CD is not None else "NOT FOUND -> CIFAR blocks skipped (attach the CIFAR-10 python dataset you used before)")
TASKS = ["fraud"] + (["cifar"] if CD is not None else [])
DATA = {"fraud": FD, "cifar": CD}
MODEL = {"fraud": "mlp", "cifar": "smallcnn"}
ROUNDS = {"fraud": P["fl_rounds"], "cifar": P["cifar_rounds"]}
DPR = {"fraud": P["dp_rounds"], "cifar": P["cifar_rounds"]}
CB = 32
def Fstd(name="nodp", **kw): d = dict(name=name, mode="nodp", B=256, opt="adamw", lr=1e-3, imb="pw", post_w=1.0, epochs=1); d.update(kw); return d
def Cstd(name, mode, opt="adamw", lr=1e-3, **kw): d = dict(name=name, mode=mode, B=CB, opt=opt, lr=lr, epochs=1); d.update(kw); return d
def std_arm(task, name="nodp", **kw): return Fstd(name, **kw) if task == "fraud" else Cstd(name, "nodp", **kw)

# fraud DP configuration: FIXED. It was chosen earlier on VALIDATION AUPRC (alpha=0.3, eps=2, seed 42; val AUPRC 0.617); it is not re-selected here.
SEL = dict(B=256, opt="sgd", lr=0.1, imb="none", post_w=20.0); bestn = "B256_sgd0.1_post20"
def Fsel(name, mode, **kw): d = dict(name=name, mode=mode, epochs=1, **SEL); d.update(kw); return d
def Fmatched(name="nodp_matched", **kw): d = dict(name=name, mode="nodp", epochs=1, B=SEL["B"], opt=SEL["opt"], lr=SEL["lr"], imb="pw", post_w=1.0); d.update(kw); return d

IID = None
if PROFILE == "smoke":
    TP = dict(diag_alphas=[0.1], diag_seed=42, dp_full_alphas=[IID, 0.1], dp_full_seeds=[42], dp_extra_alphas=[0.5], dp_extra_seeds=[42], dp_eps_full=[2.0], dp_eps_extra=[2.0],
              prox_alphas=[0.1], prox_mus=[0.1], prox_seeds=[42], cf_alphas=[IID, 0.1], cf_seeds=[42], base_seeds=[42], ff_alphas=[IID, 0.1], ff_seeds=[42],
              cdp_alphas=[0.1], cdp_seeds=[42], cdp_eps=[8.0], caps=dict(diag=.1, fraud_dp=.1, dp_prox=.1, cifar_fed=.1, base=.1, fraud_fed=.1, cifar_dp=.1))
else:
    TP = dict(diag_alphas=[0.1, 1.0], diag_seed=42,
              dp_full_alphas=[IID, 0.5, 0.1], dp_full_seeds=[42, 43, 44, 45, 46], dp_extra_alphas=[1.0, 0.3], dp_extra_seeds=[42, 43, 44], dp_eps_full=[0.5, 2.0], dp_eps_extra=[2.0],
              prox_alphas=[0.5, 0.1], prox_mus=[0.1, 1.0], prox_seeds=[42, 43, 44],
              cf_alphas=[IID, 1.0, 0.5, 0.1], cf_seeds=[42, 43, 44], base_seeds=[42, 43, 44], ff_alphas=[IID, 1.0, 0.5, 0.1], ff_seeds=[42, 43, 44, 45, 46],
              cdp_alphas=[IID, 0.5, 0.1], cdp_seeds=[42, 43], cdp_eps=[8.0, 128.0],
              caps=dict(diag=.25, fraud_dp=1.5, dp_prox=.45, cifar_fed=.5, base=.35, fraud_fed=.6, cifar_dp=.6))
CAPS = TP["caps"]
def aname(a): return "iid" if a is None else f"{float(a):g}"

# =====================================================================================================
#  T0  WHY IS fraud + DP BELOW CHANCE (AUROC < 0.5)?   same seed, no-DP vs clip-only vs DP, with per-round test AUPRC and per-client fraud counts
# =====================================================================================================
log("=== T0: diagnosis of the fraud collapse (AUROC < 0.5) ===")
DIAG_INFO = []
jobs = []
for a in TP["diag_alphas"]:
    parts = get_parts(FD["ytr_np"], a, TP["diag_seed"], 200)
    DIAG_INFO.append(dict(alpha=aname(a), seed=TP["diag_seed"], fraud_per_client=[int(FD["ytr_np"][p].sum()) for p in parts], size_per_client=[len(p) for p in parts]))
    for mk in [lambda: Fmatched(), lambda: Fsel("clip", "clip"), lambda: Fsel("dp_eps2.0", "dp", eps=2.0)]:
        jobs.append(lambda a=a, mk=mk: run_fl("fraud", FD, "mlp", a, TP["diag_seed"], mk(), DPR["fraud"], curve=True, want_diag=True, keep_scores=True))
run_grid("diag", jobs, CAPS["diag"], "T0")
print("\nFraud positives per client (the partitions used in T0):")
for d in DIAG_INFO: print(f"  alpha={d['alpha']}  seed={d['seed']}  fraud per client = {d['fraud_per_client']}   (clients with ZERO fraud: {sum(1 for x in d['fraud_per_client'] if x == 0)})")
for r in RESULTS.get("diag", []):
    if r.get("arm") == "FAILED": continue
    rid = r.get("run_id")
    if rid in SCORES:
        sc, yt = SCORES[rid]; r["auroc_raw"] = float(roc_auc_score(yt, sc)); r["auroc_if_scores_negated"] = float(roc_auc_score(yt, -sc))
    cv = CURVES.get(rid, {}).get("metric", [])
    print(f"  alpha={r['alpha']:<4} {r['arm']:<10} AUPRC={r['auprc']:.4f} AUROC={r['auroc']:.3f} val_AUROC={r['val_auroc']:.3f} | mean score fraud={r['score_pos_mean']:.3g} non-fraud={r['score_neg_mean']:.3g} "
          f"| distinct scores={r['score_unique']} | per-round test AUPRC: {[round(x, 3) for x in cv]}")
pd.DataFrame([r for r in RESULTS.get("diag", []) if r.get("arm") != "FAILED"]).to_csv(os.path.join(OUT, "raw", "results_diag.csv"), index=False)

# =====================================================================================================
#  T1  FRAUD DP, MANY SEEDS: how often does DP collapse?   (seed-major order, so a time-out leaves complete seeds)
# =====================================================================================================
log("=== T1: fraud DP, 5 seeds (IID, 0.5, 0.1) + 3 seeds (1.0, 0.3) ===")
jobs = []
def add_dp_jobs(seeds, alphas, epss):
    for s in seeds:
        for a in alphas:
            jobs.append(lambda s=s, a=a: run_fl("fraud", FD, "mlp", a, s, Fmatched(), DPR["fraud"]))
            jobs.append(lambda s=s, a=a: run_fl("fraud", FD, "mlp", a, s, Fsel("clip", "clip"), DPR["fraud"]))
            for e in epss:
                jobs.append(lambda s=s, a=a, e=e: run_fl("fraud", FD, "mlp", a, s, Fsel(f"dp_eps{e}", "dp", eps=e), DPR["fraud"]))
add_dp_jobs(TP["dp_full_seeds"], TP["dp_full_alphas"], TP["dp_eps_full"])
add_dp_jobs(TP["dp_extra_seeds"], TP["dp_extra_alphas"], TP["dp_eps_extra"])
run_grid("fraud_dp", jobs, CAPS["fraud_dp"], "T1")

# =====================================================================================================
#  T2  RESCUE ATTEMPT: DP + FedProx  (proximal term mu*(w - w_global) added to the gradient AFTER the noise: public quantity, no privacy cost)
# =====================================================================================================
log("=== T2: DP + FedProx ===")
jobs = []
for s in TP["prox_seeds"]:
    for a in TP["prox_alphas"]:
        for mu in TP["prox_mus"]:
            jobs.append(lambda s=s, a=a, mu=mu: run_fl("fraud", FD, "mlp", a, s, Fsel(f"dp_eps2.0_prox{mu}", "dp", eps=2.0, mu=mu), DPR["fraud"]))
run_grid("dp_prox", jobs, CAPS["dp_prox"], "T2")

# =====================================================================================================
#  T3  CIFAR FedAvg vs FedProx x alpha (no DP)
# =====================================================================================================
log("=== T3: CIFAR FedAvg vs FedProx ===")
jobs = []
if CD is not None:
    for s in TP["cf_seeds"]:
        for a in TP["cf_alphas"]:
            for mu in [0.0, 0.1]:
                nm = "fedavg" if mu == 0 else f"fedprox_mu{mu}"
                jobs.append(lambda s=s, a=a, mu=mu, nm=nm: run_fl("cifar", CD, "smallcnn", a, s, std_arm("cifar", nm, mu=mu), ROUNDS["cifar"]))
run_grid("cifar_fed", jobs, CAPS["cifar_fed"], "T3")

# =====================================================================================================
#  T4  BASELINES: centralized + local-only (no aggregation)
# =====================================================================================================
log("=== T4: centralized and local-only baselines ===")
jobs = []
for s in TP["base_seeds"]:
    for t in TASKS:
        B, op, lr = (256, "adamw", 1e-3) if t == "fraud" else (128, "adamw", 1e-3)
        jobs.append(lambda s=s, t=t, B=B, op=op, lr=lr: run_central(t, DATA[t], MODEL[t], s, P["central_epochs"], B, op, lr))
        for a in TP["ff_alphas"]:
            jobs.append(lambda s=s, t=t, a=a: run_local_only(t, DATA[t], MODEL[t], a, s, ROUNDS[t], 256 if t == "fraud" else CB, "adamw", 1e-3))
run_grid("base", jobs, CAPS["base"], "T4")

# =====================================================================================================
#  T5  FRAUD FedAvg vs FedProx x alpha (no DP)
# =====================================================================================================
log("=== T5: fraud FedAvg vs FedProx ===")
jobs = []
for s in TP["ff_seeds"]:
    for a in TP["ff_alphas"]:
        for mu in [0.0, 0.1]:
            nm = "fedavg" if mu == 0 else f"fedprox_mu{mu}"
            jobs.append(lambda s=s, a=a, mu=mu, nm=nm: run_fl("fraud", FD, "mlp", a, s, std_arm("fraud", nm, mu=mu), ROUNDS["fraud"]))
run_grid("fraud_fed", jobs, CAPS["fraud_fed"], "T5")

# =====================================================================================================
#  T6  CIFAR + DP with SGD (the optimiser that did not amplify the noise)
# =====================================================================================================
log("=== T6: CIFAR DP (SGD) ===")
jobs = []
if CD is not None:
    for s in TP["cdp_seeds"]:
        for a in TP["cdp_alphas"]:
            jobs.append(lambda s=s, a=a: run_fl("cifar", CD, "smallcnn", a, s, Cstd("nodp_sgd", "nodp", "sgd", 0.1), DPR["cifar"]))
            jobs.append(lambda s=s, a=a: run_fl("cifar", CD, "smallcnn", a, s, Cstd("clip_sgd", "clip", "sgd", 0.1), DPR["cifar"]))
            for e in TP["cdp_eps"]:
                jobs.append(lambda s=s, a=a, e=e: run_fl("cifar", CD, "smallcnn", a, s, Cstd(f"dp_eps{e}_sgd", "dp", "sgd", 0.1, eps=e), DPR["cifar"]))
run_grid("cifar_dp", jobs, CAPS["cifar_dp"], "T6")

# =====================================================================================================
#  STATISTICS + TABLES  (everything is printed in the log AND saved)
# =====================================================================================================
log("=== statistics ===")
ALL = pd.concat([pd.DataFrame(v) for k, v in RESULTS.items() if len(v)], ignore_index=True, sort=False)
ALL = ALL[ALL.arm != "FAILED"].copy() if "arm" in ALL else ALL
ALL["a_s"] = ALL["alpha"].map(lambda v: "iid" if str(v) in ("iid", "None") else ("n/a" if str(v) == "n/a" else f"{float(v):g}"))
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

def mdt(df, cols=None, nd=3):
    if df is None or len(df) == 0: return "_(no rows)_\n"
    d = df[cols].copy() if cols else df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda x: "" if pd.isna(x) else (f"{x:.{nd}g}"))
    return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.values) + "\n"
def blk(name): return ALL[ALL.block == name].copy() if "block" in ALL and (ALL.block == name).any() else pd.DataFrame()
AO = ["iid", "1", "0.5", "0.3", "0.1"]
def aord(d, col="a_s"):
    if len(d): d["_o"] = d[col].map(lambda v: AO.index(v) if v in AO else 99); d = d.sort_values(["_o"]).drop(columns="_o")
    return d
PREV_T = float(FD["yte"].mean()); COLLAPSE = 0.01      # AUPRC below this (about 6x prevalence) counts as "collapsed"
OUTMD = []
def show(title, df, cols=None, nd=3):
    print(f"\n----- {title} -----"); print((df[cols] if cols else df).round(nd).to_string(index=False) if (df is not None and len(df)) else "(no rows)", flush=True)
    OUTMD.append(f"\n### {title}\n\n" + mdt(df, cols, nd))

# ---------------- T1 fraud DP ----------------
FDP = blk("fraud_dp"); T1 = pd.DataFrame()
if len(FDP):
    FDP["collapsed"] = (FDP["auprc"] < COLLAPSE).astype(float); FDP["auroc_below_half"] = (FDP["auroc"] < 0.5).astype(float)
    T1 = summarize(FDP, ["a_s", "arm"], ["auprc", "auroc", "f1_valthr"]).merge(FDP.groupby(["a_s", "arm"]).agg(collapsed_frac=("collapsed", "mean"), auroc_below_half_frac=("auroc_below_half", "mean"), best_seed_auprc=("auprc", "max"), worst_seed_auprc=("auprc", "min")).reset_index(), on=["a_s", "arm"])
    T1 = aord(T1); T1.to_csv(os.path.join(OUT, "tables", "T1_fraud_dp_by_alpha.csv"), index=False)
    show("T1 fraud: no-DP vs clip-only vs DP, by alpha (collapsed = test AUPRC < 0.01; prevalence = %.4f)" % PREV_T, T1, ["a_s", "arm", "n_seeds", "auprc_mean", "auprc_std", "auprc_ci95_lo", "auprc_ci95_hi", "best_seed_auprc", "worst_seed_auprc", "collapsed_frac", "auroc_mean", "auroc_below_half_frac"], 4)
    rows = []
    for a in AO:
        g = FDP[FDP.a_s == a]
        if not len(g): continue
        nd = g[g.arm == "nodp_matched"].set_index("seed")["auprc"]
        for arm in ["clip", "dp_eps2.0", "dp_eps0.5"]:
            x = g[g.arm == arm].set_index("seed")["auprc"]; c = nd.index.intersection(x.index)
            if len(c): rows.append(dict(alpha=a, arm=arm, n=len(c), nodp_auprc=nd.loc[c].mean(), arm_auprc=x.loc[c].mean(), abs_cost=(nd.loc[c] - x.loc[c]).mean(), rel_cost_pct=100 * (nd.loc[c] - x.loc[c]).mean() / nd.loc[c].mean()))
    COST = pd.DataFrame(rows); COST.to_csv(os.path.join(OUT, "tables", "T1_dp_cost_vs_alpha.csv"), index=False)
    show("T1 cost of DP (paired by seed) vs the matched no-DP model; where the DP model is collapsed the 'cost' is a floor effect, not a trend", COST, None, 3)
    # contrasts
    for a in AO:
        g = FDP[FDP.a_s == a]
        if not len(g): continue
        for arm in ["clip", "dp_eps2.0", "dp_eps0.5"]:
            if (g.arm == arm).any(): paired(g, "auprc", dict(arm="nodp_matched"), dict(arm=arm), "T1 fraud no-DP vs DP (paired by seed)", f"alpha={a}: nodp_matched vs {arm}")
        if (g.arm == "dp_eps2.0").any() and (g.arm == "dp_eps0.5").any(): paired(g, "auprc", dict(arm="dp_eps2.0"), dict(arm="dp_eps0.5"), "T1 fraud eps 2 vs eps 0.5", f"alpha={a}: eps2 vs eps0.5")
        if (g.arm == "clip").any() and (g.arm == "dp_eps2.0").any(): paired(g, "auprc", dict(arm="clip"), dict(arm="dp_eps2.0"), "T1 fraud clip-only vs eps 2 (cost of the NOISE alone)", f"alpha={a}: clip vs eps2")

# ---------------- T2 DP + FedProx ----------------
PX = blk("dp_prox"); T2 = pd.DataFrame()
if len(PX):
    base = FDP[FDP.arm == "dp_eps2.0"] if len(FDP) else pd.DataFrame()
    cmp_ = pd.concat([base[base.a_s.isin(PX.a_s.unique()) & base.seed.isin(PX.seed.unique())], PX], ignore_index=True, sort=False)
    cmp_["collapsed"] = (cmp_["auprc"] < COLLAPSE).astype(float)
    T2 = summarize(cmp_, ["a_s", "arm"], ["auprc", "auroc"]).merge(cmp_.groupby(["a_s", "arm"]).agg(collapsed_frac=("collapsed", "mean")).reset_index(), on=["a_s", "arm"]); T2 = aord(T2)
    T2.to_csv(os.path.join(OUT, "tables", "T2_dp_plus_fedprox.csv"), index=False)
    show("T2 DP (eps=2) with and without FedProx (same seeds); FedProx adds no privacy cost", T2, ["a_s", "arm", "n_seeds", "auprc_mean", "auprc_std", "auprc_ci95_lo", "auprc_ci95_hi", "collapsed_frac", "auroc_mean"], 4)
    for a in PX.a_s.unique():
        g = cmp_[cmp_.a_s == a]
        for arm in [x for x in g.arm.unique() if "prox" in x]: paired(g, "auprc", dict(arm=arm), dict(arm="dp_eps2.0"), "T2 DP+FedProx vs DP (paired by seed)", f"alpha={a}: {arm} vs dp_eps2.0")

# ---------------- T3 / T5 FedAvg vs FedProx ----------------
CF = blk("cifar_fed"); FF = blk("fraud_fed")
for nm, d, met in [("T3 CIFAR", CF, "acc"), ("T5 fraud", FF, "auprc")]:
    if len(d):
        t = aord(summarize(d, ["a_s", "arm"], [met])); t.to_csv(os.path.join(OUT, "tables", f"{nm.split()[0]}_{nm.split()[1]}_fedavg_vs_fedprox.csv"), index=False)
        show(f"{nm}: FedAvg vs FedProx (no DP), metric = {met}", t, ["a_s", "arm", "n_seeds", f"{met}_mean", f"{met}_std", f"{met}_ci95_lo", f"{met}_ci95_hi"], 4)
        for a in d.a_s.unique(): paired(d[d.a_s == a], met, dict(arm="fedprox_mu0.1"), dict(arm="fedavg"), f"{nm} FedProx(0.1) vs FedAvg (paired by seed)", f"alpha={a}")

# ---------------- T4 baselines ----------------
BS = blk("base"); T4 = pd.DataFrame()
if len(BS):
    BS["a_s"] = BS["a_s"].astype(str)
    T4 = summarize(BS, ["task", "arm", "a_s"], ["primary"]); T4.to_csv(os.path.join(OUT, "tables", "T4_baselines.csv"), index=False)
    show("T4 baselines: centralized and local-only (primary = accuracy for CIFAR, AUPRC for fraud)", T4, ["task", "arm", "a_s", "n_seeds", "primary_mean", "primary_std", "primary_ci95_lo", "primary_ci95_hi"], 4)
    for t, d in [("cifar", CF), ("fraud", FF)]:
        if len(d) and len(BS[(BS.task == t) & (BS.arm == "local_only")]):
            for a in d.a_s.unique():
                lo = BS[(BS.task == t) & (BS.arm == "local_only") & (BS.a_s == a)]
                if len(lo):
                    tmp = pd.concat([d[(d.a_s == a) & (d.arm == "fedavg")].assign(arm="fedavg"), lo.assign(arm="local_only", **{("acc" if t == "cifar" else "auprc"): lo["primary"]})], ignore_index=True, sort=False)
                    paired(tmp, "acc" if t == "cifar" else "auprc", dict(arm="fedavg"), dict(arm="local_only"), f"T4 {t}: FedAvg vs local-only (paired by seed)", f"alpha={a}")
# ---------------- T6 CIFAR DP ----------------
CDP = blk("cifar_dp"); T6 = pd.DataFrame()
if len(CDP):
    T6 = aord(summarize(CDP, ["a_s", "arm"], ["acc"])); T6.to_csv(os.path.join(OUT, "tables", "T6_cifar_dp_sgd.csv"), index=False)
    show("T6 CIFAR + DP (SGD lr 0.1, small CNN)", T6, ["a_s", "arm", "n_seeds", "acc_mean", "acc_std", "acc_ci95_lo", "acc_ci95_hi"], 4)
    for a in CDP.a_s.unique():
        g = CDP[CDP.a_s == a]
        for e in TP["cdp_eps"]:
            if (g.arm == f"dp_eps{e}_sgd").any() and (g.arm == "nodp_sgd").any(): paired(g, "acc", dict(arm="nodp_sgd"), dict(arm=f"dp_eps{e}_sgd"), "T6 CIFAR no-DP vs DP (paired by seed)", f"alpha={a}: nodp vs eps{e}")
# ---------------- contrasts table with Holm per family ----------------
CT = pd.DataFrame(CONTRASTS)
if len(CT):
    CT["p_holm_within_family"] = np.nan
    for fam, g in CT.groupby("family"): CT.loc[g.index, "p_holm_within_family"] = holm(g["p"].values)
    CT.to_csv(os.path.join(OUT, "tables", "STATISTICAL_CONTRASTS.csv"), index=False)
    print(f"\nContrasts: {len(CT)}; significant after Holm (p<0.05): {int((CT.p_holm_within_family < 0.05).sum())}. With n=3 paired seeds the smallest reachable paired-t p is limited; seeds are not independent datasets.")
    show("Statistical contrasts (Holm within family)", CT, [c for c in ["family", "contrast", "test", "n", "mean_A", "mean_B", "diff_A_minus_B", "ci95_lo", "ci95_hi", "p", "p_holm_within_family"] if c in CT], 4)
# ---------------- blueprint-style checks ----------------
CHK = []
if len(T1):
    for a in ["iid", "0.5", "0.1"]:
        r = COST[(COST.alpha == a) & (COST.arm == "dp_eps2.0")] if len(COST) else pd.DataFrame()
        if len(r): CHK.append(dict(check=f"fraud eps=2 relative AUPRC drop < 4% (alpha={a})", measured=f"{r.rel_cost_pct.iloc[0]:.1f}% (n={int(r.n.iloc[0])})", met=bool(r.rel_cost_pct.iloc[0] < 4)))
CHK = pd.DataFrame(CHK)
if len(CHK): show("Blueprint-style checks (measured)", CHK)

# =====================================================================================================
#  FIGURES
# =====================================================================================================
log("=== figures ===")
FIGS = []
def savefig(fig, name):
    fig.tight_layout(); p = os.path.join(OUT, "figures", name); fig.savefig(p, dpi=130); plt.close(fig); FIGS.append(p)
def strip(ax, d, col, arms, title, ylab, colors):
    xs = [a for a in AO if a in set(d.a_s)]; w = 0.8 / max(len(arms), 1)
    for j, arm in enumerate(arms):
        for i, a in enumerate(xs):
            v = d[(d.a_s == a) & (d.arm == arm)][col].values
            if len(v): x0 = i - 0.4 + w * (j + 0.5); ax.scatter(np.full(len(v), x0) + np.linspace(-w / 4, w / 4, len(v)), v, s=14, color=colors[j], alpha=0.7); ax.plot([x0 - w / 2.5, x0 + w / 2.5], [np.mean(v)] * 2, color=colors[j], lw=2.5, label=arm if i == 0 or not any(h == arm for h in ax.get_legend_handles_labels()[1]) else None)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(["IID" if a == "iid" else f"a={a}" for a in xs]); ax.set_title(title, fontsize=9); ax.set_ylabel(ylab); ax.grid(alpha=0.3)
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), fontsize=7)
pal = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b"]
if len(FDP):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    strip(ax[0], FDP, "auprc", [x for x in ["nodp_matched", "clip", "dp_eps2.0", "dp_eps0.5"] if (FDP.arm == x).any()], "Fraud: test AUPRC per seed (dots) and mean (bar)", "test AUPRC", pal)
    ax[0].axhline(PREV_T, color="red", ls="--", lw=1)
    strip(ax[1], FDP, "auroc", [x for x in ["nodp_matched", "clip", "dp_eps2.0", "dp_eps0.5"] if (FDP.arm == x).any()], "Fraud: test AUROC per seed (below 0.5 = inverted ranking)", "test AUROC", pal)
    ax[1].axhline(0.5, color="red", ls="--", lw=1); savefig(fig, "T1_fraud_dp_seeds.png")
if len(T2):
    d = pd.concat([FDP[(FDP.arm == "dp_eps2.0") & FDP.a_s.isin(PX.a_s.unique()) & FDP.seed.isin(PX.seed.unique())], PX], ignore_index=True, sort=False)
    fig, ax = plt.subplots(figsize=(7, 4.2)); strip(ax, d, "auprc", sorted(d.arm.unique()), "Fraud: DP (eps=2) with and without FedProx", "test AUPRC", pal); ax.axhline(PREV_T, color="red", ls="--", lw=1); savefig(fig, "T2_dp_plus_fedprox.png")
if len(CF) or len(FF):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    if len(FF): strip(ax[0], FF, "auprc", ["fedavg", "fedprox_mu0.1"], "Fraud no-DP: FedAvg vs FedProx", "test AUPRC", pal)
    if len(CF): strip(ax[1], CF, "acc", ["fedavg", "fedprox_mu0.1"], "CIFAR no-DP: FedAvg vs FedProx", "test accuracy", pal)
    savefig(fig, "T3_T5_fedavg_vs_fedprox.png")
if len(CDP):
    fig, ax = plt.subplots(figsize=(7, 4.2)); strip(ax, CDP, "acc", [x for x in ["nodp_sgd", "clip_sgd"] + [f"dp_eps{e}_sgd" for e in TP["cdp_eps"]] if (CDP.arm == x).any()], "CIFAR + DP (SGD)", "test accuracy", pal); savefig(fig, "T6_cifar_dp.png")
try:
    from IPython.display import display, Image as _Im
    for p in FIGS: print(os.path.basename(p)); display(_Im(filename=p))
except Exception: print("figures saved:", FIGS)

# =====================================================================================================
#  REPORT, MANIFEST, ZIP  (and the whole report is printed in the log)
# =====================================================================================================
log("=== report ===")
status = pd.DataFrame([dict(block=k, planned=v["planned"], completed=v["completed"], truncated=v["truncated"]) for k, v in STATUS.items()])
rep = [f"# Targeted cell report\n\nDevice {dev} | {elapsed_h():.2f} h | data: fraud = **{DATA_FLAGS['fraud_source']}**; CIFAR = **{DATA_FLAGS['cifar_source']}**\n",
       f"Fraud DP configuration (fixed, chosen earlier on validation AUPRC): `{bestn}` {SEL}. Test prevalence {PREV_T:.4f}; 'collapsed' = test AUPRC < {COLLAPSE}.\n",
       "\n## Completion status (TRUNCATED = hit its time cap)\n\n" + mdt(status), "\n## T0 diagnosis (printed above; raw in raw/results_diag.csv)\n"]
for d in DIAG_INFO: rep.append(f"- alpha={d['alpha']}, seed {d['seed']}: fraud per client {d['fraud_per_client']}\n")
rep += OUTMD
rep.append("\n## Honest limits\n- Seeds change initialisation and the Dirichlet partition draw; they are not independent datasets. Intervals are t-intervals over seeds.\n- CIFAR uses the small CNN on a 10k subset, not ResNet-10.\n- Hyper-parameter selection of the fraud DP config was done on validation data and is not charged to epsilon.\n- Not run here: Byzantine, compression, breakpoints, local epochs (their earlier results stand with their stated seed counts).\n- Anything marked TRUNCATED above is incomplete.\n")
open(os.path.join(OUT, "report_targeted.md"), "w").write("".join(rep))
print("\n" + "=" * 100 + "\nFULL REPORT (same text as report_targeted.md)\n" + "=" * 100); print("".join(rep))
json.dump(dict(profile=PROFILE, hours=round(elapsed_h(), 2), status=STATUS, fixed_dp_config=SEL, tp={k: v for k, v in TP.items()}), open(os.path.join(OUT, "manifest.json"), "w"), default=str, indent=1)
zp = shutil.make_archive("/kaggle/working/gap_targeted_package" if os.path.exists("/kaggle/working") else os.path.join(os.path.dirname(OUT), "gap_targeted_package"), "zip", OUT)
log("DONE. ZIP (download this):", zp)
print("\nOUTPUT FILES:"); [print("  ", os.path.relpath(os.path.join(dp, f), OUT)) for dp, _, fs in os.walk(OUT) if "_data" not in dp for f in sorted(fs)]

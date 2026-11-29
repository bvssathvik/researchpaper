"""RDP accountant for the Poisson-subsampled Gaussian mechanism (integer orders), extracted unchanged from
experiments/resnet10_matched_epoch/cell2_RESNET_FINAL_CELL.py. Cross-checked against Opacus (eps=4.6547 for q=0.032, sigma=1.1, 600 steps, delta=1e-5)."""
import math
import numpy as np
from scipy.special import gammaln, logsumexp
DELTA = 1e-5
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

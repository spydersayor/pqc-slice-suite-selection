"""pqcsel: simulator and selection policies for security-constrained PQC suite selection
in 6G network slices (COMS2 2026 revision).  All coefficients are ASSUMED, not measured."""
import numpy as np

# ---- Table 2: configured suites (bytes) ------------------------------------
KEM = {"ML-KEM-512": dict(pk=800, ct=768, lab=1, t=0.10),
       "ML-KEM-768": dict(pk=1184, ct=1088, lab=3, t=0.15),
       "ML-KEM-1024": dict(pk=1568, ct=1568, lab=5, t=0.22)}
SIG = {"Falcon-512": dict(pk=897, sig=666, lab=1, t=0.35, falcon=True),
       "ML-DSA-44": dict(pk=1312, sig=2420, lab=2, t=0.30, falcon=False),
       "ML-DSA-65": dict(pk=1952, sig=3309, lab=3, t=0.50, falcon=False),
       "Falcon-1024": dict(pk=1793, sig=1280, lab=5, t=0.75, falcon=True),
       "ML-DSA-87": dict(pk=2592, sig=4627, lab=5, t=0.80, falcon=False)}
SUITES = [("ML-KEM-512", "Falcon-512"), ("ML-KEM-512", "ML-DSA-44"),
          ("ML-KEM-768", "Falcon-512"), ("ML-KEM-768", "ML-DSA-65"),
          ("ML-KEM-1024", "Falcon-1024"), ("ML-KEM-1024", "ML-DSA-87")]
NA = len(SUITES)
W = np.array([KEM[k]["pk"] + KEM[k]["ct"] + SIG[s]["pk"] + SIG[s]["sig"] for k, s in SUITES], float)
LAB = np.array([min(KEM[k]["lab"], SIG[s]["lab"]) for k, s in SUITES])
C_KEM = np.array([KEM[k]["t"] for k, s in SUITES])
C_SIG = np.array([SIG[s]["t"] for k, s in SUITES])
IS_FALCON = np.array([SIG[s]["falcon"] for k, s in SUITES])
NAME = [f"{k}+{s}" for k, s in SUITES]

# ---- Table 1: provisional slice profiles ------------------------------------
SLICES = {  # min label, RTT ms, BW Mbps, latency budget ms, energy budget mJ, CPU slowdown, radio mJ/B
    "URLLC": dict(minlab=3, rtt=(1, 3), bw=(20, 100), Lb=8.0, Eb=60.0, S=3.0, R=0.0008),
    "eMBB":  dict(minlab=3, rtt=(8, 25), bw=(50, 400), Lb=60.0, Eb=200.0, S=1.5, R=0.0005),
    "mMTC":  dict(minlab=1, rtt=(30, 120), bw=(0.1, 2), Lb=400.0, Eb=25.0, S=40.0, R=0.0030)}
P_CPU = 0.5  # mJ/ms, assumed
SEEDS = [42, 123, 2026, 7, 99]

# device classes of the extended scenario S2 (stylised; see paper Sect. 6.5)
DEV_M = np.array([1.5, 1.0, 0.5])      # processing-time multiplier
DEV_FALCON = np.array([6.0, 1.5, 1.0])  # extra multiplier on Falcon signing time (FPU dependence)
DEV_P = {"URLLC": [0.1, 0.4, 0.5], "eMBB": [0.0, 0.3, 0.7], "mMTC": [0.7, 0.25, 0.05]}

def sample_contexts(slice_name, n, rng):
    p = SLICES[slice_name]
    rtt = rng.uniform(*p["rtt"], n); bw = rng.uniform(*p["bw"], n)
    q = rng.uniform(0, 1, n)
    dev = rng.choice(3, n, p=DEV_P[slice_name])
    return dict(rtt=rtt, bw=bw, q=q, dev=dev)

def features(slice_name, ctx, extended=False):
    p = SLICES[slice_name]
    r = (ctx["rtt"] - p["rtt"][0]) / (p["rtt"][1] - p["rtt"][0])
    b = (ctx["bw"] - p["bw"][0]) / (p["bw"][1] - p["bw"][0])
    cols = [np.ones_like(r), r, b, ctx["q"]]
    if extended:
        cols += [(ctx["dev"] == 1).astype(float), (ctx["dev"] == 2).astype(float)]
    return np.stack(cols, 1)

def costs(slice_name, ctx, model="S1", falcon_mult=1.0, proc_scale=1.0, radio_scale=1.0, bw_scale=1.0):
    """Return latency L, energy E, reward Rw (each n x NA) and eligibility mask (NA,)."""
    p = SLICES[slice_name]
    rtt = ctx["rtt"][:, None]; bw = ctx["bw"][:, None] * bw_scale
    tsig = np.broadcast_to(C_SIG, (len(rtt), NA)).copy()
    tsig[:, IS_FALCON] *= falcon_mult
    if model == "S2":
        m = DEV_M[ctx["dev"]][:, None]; f = DEV_FALCON[ctx["dev"]][:, None]
        tsig[:, IS_FALCON] *= f
        proc = (C_KEM[None, :] + tsig) * m
    else:
        proc = C_KEM[None, :] + tsig
    proc = proc * proc_scale
    L = rtt + 8.0 * W[None, :] / (bw * 1e6) * 1e3 + proc * p["S"]
    E = proc * p["S"] * P_CPU + W[None, :] * p["R"] * radio_scale
    if model == "S2":
        wq = 0.5 + 1.5 * (1.0 - ctx["q"])[:, None]   # battery-dependent energy weight
    else:
        wq = 1.0
    Rw = 1.0 / (1.0 + L / p["Lb"] + wq * E / p["Eb"])
    return L, E, Rw, (LAB >= p["minlab"])

# ---- policies ---------------------------------------------------------------
def run_policy(name, slice_name, ctx, L, E, Rw, elig, rng, extended=False, calib=None, lam=0.5):
    """Return array of chosen arm indices for the request sequence."""
    p = SLICES[slice_name]; n = Rw.shape[0]
    el = np.where(elig)[0]
    smallest = el[np.argmin(W[el])]
    X = features(slice_name, ctx, extended)
    d = X.shape[1]
    ch = np.empty(n, int)
    viol = ((L > p["Lb"]) | (E > p["Eb"]))
    if name == "Random":
        return rng.choice(el, n)
    if name == "Static":
        return np.full(n, 3 if elig[3] else smallest)
    if name == "Heuristic":
        return np.full(n, 3 if (slice_name == "eMBB" and elig[3]) else smallest)
    if name == "Smallest-Eligible":
        return np.full(n, smallest)
    if name == "Calibrated-Fixed":      # best fixed suite on a separate calibration trace
        return np.full(n, calib["fixed"])
    if name == "Device-Rule":           # simple context-aware rule: best suite per device class on calibration trace
        return calib["by_dev"][ctx["dev"]]
    if name == "Budget-Enforcing":      # model-based; feasible set first, then max reward; else min worst overshoot
        out = np.empty(n, int)
        ok = (L <= p["Lb"]) & (E <= p["Eb"]) & elig[None, :]
        score = np.where(ok, Rw, -np.inf)
        over = np.maximum(L / p["Lb"], E / p["Eb"]); over = np.where(elig[None, :], over, np.inf)
        has = ok.any(1)
        out[has] = np.argmax(score[has], 1)
        out[~has] = np.argmin(over[~has], 1)
        return out
    if name == "Oracle":
        return el[np.argmax(Rw[:, el], 1)]
    # ---- learners ----
    if name.startswith("Epsilon-Greedy"):
        s = np.zeros(NA); c = np.zeros(NA)
        for i in range(n):
            if rng.random() < 0.1:
                a = rng.choice(el)
            else:
                avg = np.where(c > 0, s / np.maximum(c, 1), 0.0)
                a = el[np.argmax(avg[el])]
            r = Rw[i, a] - (lam * viol[i, a] if name.endswith("-P") else 0.0)
            s[a] += r; c[a] += 1; ch[i] = a
        return ch
    A = np.stack([np.eye(d) for _ in range(NA)]); b = np.zeros((NA, d))
    for i in range(n):
        x = X[i]
        sc = np.full(NA, -np.inf)
        for a in el:
            Ai = np.linalg.inv(A[a]); th = Ai @ b[a]
            if name.startswith("LinUCB"):
                sc[a] = th @ x + 0.6 * np.sqrt(x @ Ai @ x)
            else:  # Linear TS
                ths = rng.multivariate_normal(th, (0.3 ** 2) * Ai)
                sc[a] = ths @ x
        a = int(np.argmax(sc)); ch[i] = a
        r = Rw[i, a] - (lam * viol[i, a] if name.endswith("-P") else 0.0)
        A[a] += np.outer(x, x); b[a] += r * x
    return ch

BASE_POLICIES = ["Random", "Static", "Heuristic", "Smallest-Eligible", "Epsilon-Greedy", "LinUCB", "Linear TS"]

def calibrate(slice_name, model, n=2000, seed=777):
    rng = np.random.default_rng(seed)
    ctx = sample_contexts(slice_name, n, rng)
    L, E, Rw, elig = costs(slice_name, ctx, model)
    el = np.where(elig)[0]
    fixed = el[np.argmax(Rw[:, el].mean(0))]
    by_dev = np.full(3, fixed)
    for dv in range(3):
        m = ctx["dev"] == dv
        if m.sum() > 20:
            by_dev[dv] = el[np.argmax(Rw[m][:, el].mean(0))]
    return dict(fixed=int(fixed), by_dev=by_dev)

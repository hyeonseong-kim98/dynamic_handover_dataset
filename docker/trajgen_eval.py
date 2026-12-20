"""Re-implementation of the paper's nonparametric robot trajectory generation
(Sec. IV-A.2/3, Eqs. 4-6) and of its Table I evaluation protocol.

The authors did not release this code; everything below follows the paper's
text, and every value the paper does not state is a choice of this script
(see the constants below and the replication log).

* receiver pose x^r = receiver base (ZED joint 0, pelvis) xy; giver pose x^g =
  OptiTrack object xyz (the paper uses the object pose as the giver wrist).
* flow f_k: x -> x_dot of every dataset trajectory k is a GP; "Ours" uses a
  sparse pseudo-input GP (FITC) with inducing points spread uniformly in time
  (inducing ratio 0.4, as in Table I); "full GP" (ratio 1.0) stands in for
  IAAL, which uses a full GP.
* distance d (Eq. 4) = mean over observed frames of
  kappa * d_cos(x_dot_obs, mu_k(x_obs)) + sigma_k^2(x_obs) (variance normalised
  by the signal variance); similarity sim_k = exp(-d) (Eq. 5).
* prediction (Eq. 6): top-K most similar training trajectories; for each, the
  time index whose receiver pose is closest to the current receiver pose; the
  giver trajectories from those indices on, truncated to the shortest, averaged
  with weights sim_k / sum(sim).
* RMS error between predicted and ground-truth future giver trajectory, at
  every EVAL_STEP-th frame of each test trajectory, averaged per trajectory;
  stratified 10-fold split over ID/OOD with a fixed seed; mean +- std over the
  10 folds, separately for ID and OOD test trajectories.

Usage: python3 trajgen_eval.py <whole_motions dir> <seed> <output dir>
"""
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import StratifiedKFold

FPS = 30.0
LENGTH_SCALE = 0.25      # m, RBF length scale of the flow GP (not given in the paper)
NOISE = 0.1              # noise variance relative to signal variance 1 (not given)
KAPPA = 1.0              # weight of the cosine term in Eq. 4 (not given)
TOP_K = 5                # number of similar trajectories used in Eq. 6 (not given)
V_MIN = 0.05             # m/s; slower observed frames carry no direction, cosine term = 0
VEL_LAG = 5              # frames; causal finite difference for the observed velocity
T_START = 10             # first prediction frame (needs some observed history)
EVAL_STEP = 5            # predict every EVAL_STEP frames
CHUNK = 100              # training trajectories per batched GP evaluation


def load(data_dir):
    names = sorted(n for n in os.listdir(data_dir) if n.endswith(".pkl"))
    rec, giv, ood = [], [], []
    for name in names:
        with open(os.path.join(data_dir, name), "rb") as f:
            d = pickle.load(f)
        rec.append(np.asarray(d["pose_receiver"])[:, 0, :2])
        giv.append(np.asarray(d["pose_object"]))
        ood.append(name.startswith("motion_variation"))
    return names, rec, giv, np.array(ood)


def rbf(a, b):
    d2 = ((a[..., :, None, :] - b[..., None, :, :]) ** 2).sum(-1)
    return np.exp(-0.5 * d2 / LENGTH_SCALE ** 2)


def fit_flow(x, ratio):
    """FITC sparse GP x (n,2) -> unit-scaled velocity (n,2). Returns inducing
    points U, weight matrix Wm (mean = K*u Wm) and A (var = 1 - k*u A ku*)."""
    xs = gaussian_filter1d(x, 2.0, axis=0, mode="nearest")
    v = np.gradient(xs, 1.0 / FPS, axis=0)
    v = v / 0.5  # roughly unit scale (walking speed); the cosine term is scale free
    n = len(xs)
    m = n if ratio >= 1.0 else max(2, int(round(ratio * n)))
    u = xs[np.unique(np.linspace(0, n - 1, m).round().astype(int))]
    kuu = rbf(u, u) + 1e-6 * np.eye(len(u))
    kuf = rbf(u, xs)
    kuu_inv = np.linalg.inv(kuu)
    qff = np.einsum("ij,ik,kj->j", kuf, kuu_inv, kuf)
    lam = np.clip(1.0 - qff, 0.0, None) + NOISE
    sigma = np.linalg.inv(kuu + (kuf / lam) @ kuf.T)
    wm = sigma @ (kuf / lam) @ v
    a = kuu_inv - sigma
    return u, wm, a


def pack(models, idx):
    """Pad the models of the trajectories idx into batched arrays."""
    mmax = max(len(models[k][0]) for k in idx)
    U = np.full((len(idx), mmax, 2), 1e3)  # far away -> zero kernel for padding
    W = np.zeros((len(idx), mmax, 2))
    A = np.zeros((len(idx), mmax, mmax))
    for j, k in enumerate(idx):
        u, wm, a = models[k]
        U[j, :len(u)], W[j, :len(u)], A[j, :len(u), :len(u)] = u, wm, a
    return U, W, A


def distances(models, rec_i):
    """d(xi_o(t_c); xi_k) for every training trajectory k and every t_c (Eq. 4)."""
    n = len(rec_i)
    v = np.zeros_like(rec_i)
    v[VEL_LAG:] = (rec_i[VEL_LAG:] - rec_i[:-VEL_LAG]) * FPS / VEL_LAG
    v[:VEL_LAG] = v[VEL_LAG]
    speed = np.linalg.norm(v, axis=1)
    moving = speed > V_MIN
    order = np.argsort([len(m[0]) for m in models])  # bucket by size to limit padding
    out = np.empty((len(models), n), dtype=np.float32)
    for s in range(0, len(order), CHUNK):
        idx = order[s:s + CHUNK]
        U, W, A = pack(models, idx)
        ks = rbf(rec_i[None], U)                        # (c, n, m)
        mu = ks @ W                                      # (c, n, 2)
        var = np.clip(1.0 - np.einsum("cnm,cnm->cn", ks @ A, ks), 0.0, 1.0)
        cos = (mu * v).sum(-1) / (np.linalg.norm(mu, axis=-1) * speed + 1e-9)
        dcos = np.where(moving, 1.0 - cos, 0.0)
        c = KAPPA * dcos + var
        out[idx] = np.cumsum(c, axis=1) / np.arange(1, n + 1)
    return out


def predict(d_tc, train_idx, rec, giv, x_now, top_k, uniform=False):
    if uniform:
        sel = train_idx
        w = np.ones(len(sel))
    else:
        dk = d_tc[train_idx]
        part = np.argpartition(dk, top_k)[:top_k]
        sel = train_idx[part]
        w = np.exp(-dk[part].astype(float))
    futures = []
    for k in sel:
        tk = int(np.argmin(np.linalg.norm(rec[k] - x_now, axis=1)))
        futures.append(giv[k][tk:])
    T = min(len(f) for f in futures)
    w = w / w.sum()
    return sum(wi * f[:T] for wi, f in zip(w, futures))


def evaluate(names, rec, giv, ood, ratio, seed, methods):
    t0 = time.perf_counter()
    models = [fit_flow(r, ratio) for r in rec]
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    D = [distances(models, r) for r in rec]
    t_dist = time.perf_counter() - t0
    n_query = sum(len(r) for r in rec)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    per_fold = {m: {"ID": [], "OOD": []} for m in methods}
    for train_idx, test_idx in skf.split(np.zeros(len(rec)), ood.astype(int)):
        fold = {m: {"ID": [], "OOD": []} for m in methods}
        for i in test_idx:
            errs = {m: [] for m in methods}
            for tc in range(T_START, len(rec[i]) - 1, EVAL_STEP):
                for m in methods:
                    pred = predict(D[i][:, tc], train_idx, rec, giv, rec[i][tc], TOP_K, uniform=(m == "uniform"))
                    gt = giv[i][tc:tc + len(pred)]
                    pred = pred[:len(gt)]
                    errs[m].append(np.sqrt(((pred - gt) ** 2).sum(1).mean()))
            for m in methods:
                fold[m]["OOD" if ood[i] else "ID"].append(np.mean(errs[m]))
        for m in methods:
            for g in ("ID", "OOD"):
                per_fold[m][g].append(1e3 * float(np.mean(fold[m][g])))
    return per_fold, {"fit_s": t_fit, "dist_s": t_dist,
                      "dist_ms_per_query_all_1000": 1e3 * t_dist / n_query}


def main(data_dir, seed, out_dir):
    names, rec, giv, ood = load(data_dir)
    print(f"[trajgen] {len(names)} trajectories ({(~ood).sum()} ID, {ood.sum()} OOD); "
          f"stratified 10-fold, seed {seed}; K={TOP_K}, kappa={KAPPA}, l={LENGTH_SCALE} m")
    results = {}
    runs = [("Ours (SPGP, inducing ratio 0.4)", 0.4, ["topk", "uniform"]),
            ("Full GP (IAAL-like, ratio 1.0)", 1.0, ["topk"])]
    for label, ratio, methods in runs:
        per_fold, timing = evaluate(names, rec, giv, ood, ratio, seed, methods)
        results[label] = {"per_fold_mm": per_fold, "timing": timing}
        for m in methods:
            name = label if m == "topk" else "Baseline: uniform weights over all training trajectories"
            idm, oodm = per_fold[m]["ID"], per_fold[m]["OOD"]
            results[label][m] = {"ID": [float(np.mean(idm)), float(np.std(idm))],
                                 "OOD": [float(np.mean(oodm)), float(np.std(oodm))]}
            print(f"[trajgen] {name:58s} ID {np.mean(idm):6.2f} +- {np.std(idm):5.2f} mm   "
                  f"OOD {np.mean(oodm):6.2f} +- {np.std(oodm):5.2f} mm")
        print(f"[trajgen]   timing ratio {ratio}: GP fit {timing['fit_s']:.1f} s for 1000 trajectories, "
              f"similarity to all 1000 trajectories {timing['dist_ms_per_query_all_1000']:.2f} ms per observed frame")
    with open(os.path.join(out_dir, "trajgen_results.json"), "w") as f:
        json.dump(results, f, indent=1)

    ours = results[runs[0][0]]
    id_m, ood_m = ours["topk"]["ID"][0], ours["topk"]["OOD"][0]
    base_id = ours["uniform"]["ID"][0]
    print("[trajgen] paper Table I (Ours): ID 55.13 +- 2.48 mm, OOD 61.83 +- 5.32 mm; "
          "IAAL: ID 55.10 +- 2.28, OOD 61.82 +- 4.82")
    ok = id_m <= 2 * 55.13 and ood_m <= 2 * 61.83 and ood_m > id_m and id_m < base_id
    print(f"[trajgen] criterion (ID <= 110.3 mm, OOD <= 123.7 mm, OOD > ID, beats uniform baseline): "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))

"""Post-hoc diagnostics (fold 0 only, not part of run_demo.sh): RMS vs horizon for top-K similarity,
uniform weights, oracle top-K (chosen by true future giver error) and
nearest-receiver-position top-K."""
import os
import sys
import numpy as np
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trajgen_eval as te  # noqa: E402

names, rec, giv, ood = te.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "whole_motions"))
models = [te.fit_flow(r, 0.4) for r in rec]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
train_idx, test_idx = next(skf.split(np.zeros(len(rec)), ood.astype(int)))
H = {"h0 (current frame)": 1, "h 0.5 s": 15, "h 1 s": 30, "h 2 s": 60, "full (as main eval)": 10**6}
res = {m: {h: {"ID": [], "OOD": []} for h in H} for m in ["topk", "uniform", "oracle", "nearest_pos", "static_now"]}

def futures(sel, x_now):
    out = []
    for k in sel:
        tk = int(np.argmin(np.linalg.norm(rec[k] - x_now, axis=1)))
        out.append(giv[k][tk:])
    return out

for i in test_idx:
    D = te.distances(models, rec[i])
    g = "OOD" if ood[i] else "ID"
    per = {m: {h: [] for h in H} for m in res}
    for tc in range(te.T_START, len(rec[i]) - 1, te.EVAL_STEP):
        x = rec[i][tc]
        gt_full = giv[i][tc:]
        fut_all = futures(train_idx, x)
        errs_all = []
        for f in fut_all:
            T = min(len(f), len(gt_full))
            errs_all.append(np.sqrt(((f[:T] - gt_full[:T]) ** 2).sum(1).mean()))
        errs_all = np.array(errs_all)
        dk = D[train_idx, tc].astype(float)
        cand = {
            "topk": np.argsort(dk)[:5],
            "oracle": np.argsort(errs_all)[:5],
            "nearest_pos": np.argsort([np.linalg.norm(rec[k][:tc + 1][-1] - x) if len(rec[k]) > tc else 9 for k in train_idx])[:5],
            "uniform": np.arange(len(train_idx)),
        }
        for m, sel in cand.items():
            w = np.exp(-dk[sel]) if m == "topk" else np.ones(len(sel))
            w = w / w.sum()
            fs = [fut_all[j] for j in sel]
            T = min(len(f) for f in fs)
            pred = sum(wi * f[:T] for wi, f in zip(w, fs))
            for h, hl in H.items():
                n = min(hl, len(pred), len(gt_full))
                per[m][h].append(np.sqrt(((pred[:n] - gt_full[:n]) ** 2).sum(1).mean()))
        for h, hl in H.items():  # hold the current true object position (uses giver info: reference only)
            n = min(hl, len(gt_full))
            per["static_now"][h].append(np.sqrt(((gt_full[:n] - gt_full[0]) ** 2).sum(1).mean()))
    for m in res:
        for h in H:
            res[m][h][g].append(np.mean(per[m][h]))

print(f"fold 0: {sum(~ood[test_idx])} ID, {sum(ood[test_idx])} OOD test trajectories")
for m in res:
    for h in H:
        print(f"{m:12s} {h:22s} ID {1e3*np.mean(res[m][h]['ID']):7.1f} mm  OOD {1e3*np.mean(res[m][h]['OOD']):7.1f} mm")

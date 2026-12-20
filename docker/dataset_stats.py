"""Integrity check and summary statistics of the Dynamic Handover Dataset.

Checks the numbers stated in the README and paper (Sec. V-A.2): 1,000 motions,
900 in-distribution (motion_normal_*) and 100 out-of-distribution
(motion_variation_*), recorded at 30 Hz, each with ZED body poses (34 joints)
of giver and receiver plus the OptiTrack object pose and quaternion.

Usage: python3 dataset_stats.py <whole_motions dir> <output json>
"""
import json
import os
import pickle
import sys

import numpy as np

FPS = 30.0
KEYS = ("pose_giver", "pose_receiver", "pose_object", "quat_object")


def main(data_dir, out_json):
    names = sorted(n for n in os.listdir(data_dir) if n.endswith(".pkl"))
    groups = {"normal": [], "variation": []}
    problems = []
    for name in names:
        kind = name.split("_")[1]
        with open(os.path.join(data_dir, name), "rb") as f:
            d = pickle.load(f)
        missing = [k for k in KEYS if k not in d]
        if missing:
            problems.append(f"{name}: missing {missing}")
            continue
        pg, pr = np.asarray(d["pose_giver"]), np.asarray(d["pose_receiver"])
        po, qo = np.asarray(d["pose_object"]), np.asarray(d["quat_object"])
        n = len(po)
        if pg.shape != (n, 34, 3) or pr.shape != (n, 34, 3) or qo.shape != (n, 4):
            problems.append(f"{name}: shapes {pg.shape} {pr.shape} {po.shape} {qo.shape}")
            continue
        if not all(np.isfinite(a).all() for a in (pg, pr, po, qo)):
            problems.append(f"{name}: non-finite values")
        qn = np.linalg.norm(qo, axis=1)
        if np.abs(qn - 1).max() > 1e-3:
            problems.append(f"{name}: quaternion norm off by {np.abs(qn - 1).max():.4f}")
        rec = pr[:, 0, :2]
        groups.setdefault(kind, []).append({
            "name": name,
            "frames": n,
            "rec_path_m": float(np.linalg.norm(np.diff(rec, axis=0), axis=1).sum()),
            "rec_start_dist_m": float(np.linalg.norm(rec[0] - po[0, :2])),
            "rec_end_dist_m": float(np.linalg.norm(rec[-1] - po[-1, :2])),
            "obj_path_m": float(np.linalg.norm(np.diff(po, axis=0), axis=1).sum()),
            "rec_mean_speed": float(np.linalg.norm(np.diff(rec, axis=0), axis=1).mean() * FPS),
        })

    summary = {"total": sum(len(v) for v in groups.values()), "problems": problems}
    for kind, rows in groups.items():
        fr = np.array([r["frames"] for r in rows])
        summary[kind] = {
            "count": len(rows),
            "frames_min": int(fr.min()), "frames_median": float(np.median(fr)),
            "frames_max": int(fr.max()),
            "duration_mean_s": float(fr.mean() / FPS),
            "receiver_path_mean_m": float(np.mean([r["rec_path_m"] for r in rows])),
            "receiver_speed_mean_mps": float(np.mean([r["rec_mean_speed"] for r in rows])),
            "receiver_start_to_object_m": float(np.mean([r["rec_start_dist_m"] for r in rows])),
            "object_path_mean_m": float(np.mean([r["obj_path_m"] for r in rows])),
        }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=1)

    print(f"[stats] files: {summary['total']}  "
          f"ID (normal): {summary['normal']['count']}  OOD (variation): {summary['variation']['count']}")
    for kind in ("normal", "variation"):
        s = summary[kind]
        print(f"[stats] {kind:9s}: frames {s['frames_min']}/{s['frames_median']:.0f}/{s['frames_max']} "
              f"(min/median/max), mean duration {s['duration_mean_s']:.2f} s at 30 Hz, "
              f"receiver path {s['receiver_path_mean_m']:.2f} m at {s['receiver_speed_mean_mps']:.2f} m/s, "
              f"object path {s['object_path_mean_m']:.2f} m")
    print(f"[stats] integrity problems: {len(problems)}")
    for p in problems[:10]:
        print("[stats]   " + p)
    ok = (summary["total"] == 1000 and summary["normal"]["count"] == 900
          and summary["variation"]["count"] == 100 and not problems)
    print(f"[stats] CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))

"""Headless version of notebooks/demo_r2h_motion_player.ipynb.

Loads the authors' MuJoCo UR5e handover scene and, for a few recorded
human-to-human motions, makes the robot tool frame follow the recorded object
(giver hand) pose with the authors' solve_ik(), exactly as the notebook's
visualiser loop does, but without opening a viewer. Also loads the H2H scene
(floor_isaac_style.xml) used by demo_h2h_motion_player.ipynb.

Usage: python3 r2h_replay.py <repo root> <n motions> <seed> <output json>
"""
import contextlib
import io
import json
import os
import pickle
import sys
import time

import numpy as np


def main(root, n_motions, seed, out_json):
    sys.path.append(os.path.join(root, "package", "helper"))
    sys.path.append(os.path.join(root, "package", "mujoco_usage"))
    from mujoco_parser import MuJoCoParserClass, solve_ik  # pylint: disable=import-outside-toplevel
    from transformation import rpy2r  # pylint: disable=import-outside-toplevel

    # The notebooks pass paths relative to notebooks/; the parser joins them
    # with its own working directory, so run from there.
    os.chdir(os.path.join(root, "notebooks"))
    env_h2h = MuJoCoParserClass(name="handover", rel_xml_path="../data/assets/ur5e/floor_isaac_style.xml",
                                verbose=False)
    print(f"[replay] H2H scene loaded: {env_h2h.n_body} bodies")
    env = MuJoCoParserClass(name="handover", rel_xml_path="../data/assets/ur5e/handover_scene.xml",
                            verbose=False)
    print(f"[replay] R2H scene loaded: {env.n_body} bodies, {env.n_joint} joints")

    joint_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    idxs_fwd = env.get_idxs_fwd(joint_names=joint_names)
    init_q = [-1.49194225, -1.42738526, 2.13327598, -0.70220845, -0.0491743, -0.00317383]

    data_dir = os.path.join(root, "data", "whole_motions")
    names = sorted(os.listdir(data_dir))
    rng = np.random.default_rng(seed)
    picks = sorted(rng.choice(len(names), size=n_motions, replace=False).tolist())
    results = []
    for idx in picks:
        with open(os.path.join(data_dir, names[idx]), "rb") as f:
            m = pickle.load(f)
        pose_object = np.asarray(m["pose_object"])
        env.reset()
        env.forward()
        errs, clipped, dqs = [], 0, []
        q_prev = None
        t0 = time.perf_counter()
        for t, p_object in enumerate(pose_object):
            v = p_object - env.get_p_body("ur_base")
            R_trgt = rpy2r([0, 0, np.arctan2(v[1], v[0]) - np.pi / 2]) @ rpy2r([0, np.pi, 0])
            p_trgt = p_object - np.array([0, 0, 0.1])
            p_sh = env.get_p_body("ur_shoulder_link")
            ext = np.linalg.norm(p_trgt - p_sh)
            if ext > 0.828:
                p_trgt = p_sh + (p_trgt - p_sh) / ext * 0.828
                clipped += 1
            elif ext < 0.5:
                p_trgt = p_sh + (p_trgt - p_sh) / ext * 0.5
                clipped += 1
            q_init = init_q if t == 0 else env.get_qpos_joints(joint_names)
            with contextlib.redirect_stdout(io.StringIO()):
                q, _, _ = solve_ik(env=env, joint_names_for_ik=joint_names, body_name_trgt="ur_tcp_link",
                                   q_init=q_init, p_trgt=p_trgt, R_trgt=R_trgt)
            env.forward(q=q, joint_idxs=idxs_fwd)
            errs.append(float(np.linalg.norm(env.get_p_body("ur_tcp_link") - p_trgt)))
            if q_prev is not None:
                dqs.append(float(np.abs(np.asarray(q) - q_prev).max()))
            q_prev = np.asarray(q)
        dt = time.perf_counter() - t0
        errs = np.array(errs)
        r = {"motion": names[idx], "frames": len(errs), "pos_err_mean_mm": 1e3 * errs.mean(),
             "pos_err_max_mm": 1e3 * errs.max(), "frac_below_1cm": float((errs < 0.01).mean()),
             "clipped_frames": clipped, "max_joint_step_rad": max(dqs) if dqs else 0.0,
             "ms_per_frame": 1e3 * dt / len(errs)}
        results.append(r)
        print(f"[replay] {r['motion']:24s} {r['frames']:3d} frames  TCP error mean {r['pos_err_mean_mm']:.1f} mm "
              f"max {r['pos_err_max_mm']:.1f} mm  <1 cm: {100 * r['frac_below_1cm']:.0f}%  "
              f"clipped targets: {clipped}  max joint step {r['max_joint_step_rad']:.3f} rad  "
              f"{r['ms_per_frame']:.1f} ms/frame")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=1)
    frac = float(np.mean([r["frac_below_1cm"] for r in results]))
    print(f"[replay] frames with TCP within 1 cm of the (clipped) target: {100 * frac:.1f}%")
    ok = len(results) == n_motions and all(np.isfinite(r["pos_err_mean_mm"]) for r in results)
    print(f"[replay] CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))

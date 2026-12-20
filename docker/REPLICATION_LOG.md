---
venue: ICRA
year: 2025
repo: hyeonseong-kim98__dynamic_handover_dataset
url: https://github.com/hyeonseong-kim98/dynamic_handover_dataset
commit: d1c1691
paper: Learning-Based Dynamic Robot-to-Human Handover
languages: Python, Jupyter Notebook
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/dataset_stats.py, docker/r2h_replay.py, docker/trajgen_eval.py, docker/diag_horizon_oracle.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: bundled (1000 handover motions, 207 MB of pickles, plus MuJoCo assets)
demo: dataset integrity check (1000 = 900 ID + 100 OOD) and statistics; headless replay of the R2H notebook (UR5e follows the recorded object with the authors' solve_ik); re-implemented SPGP trajectory generation evaluated with stratified 10-fold CV as in Table I
run_command: docker build -t osrr/hyeonseong-kim98__dynamic_handover_dataset:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/hyeonseong-kim98__dynamic_handover_dataset:demo
result: partial
result_detail: "dataset verified (1000 motions = 900 ID + 100 OOD, 30 Hz, 0 integrity problems); R2H notebook replay headless with the authors' IK, 5 motions, TCP within 1 cm on 100% of frames; trajectory generator not released, own re-implementation of Eqs. 4-6 gives Table I RMS ID 155.7 +- 5.3 mm / OOD 265.2 +- 33.3 mm vs paper 55.13 +- 2.48 / 61.83 +- 5.32 mm, no better than a uniform-weight baseline (156.0 / 224.8 mm); pre-set criterion FAIL"
fixes: requirements.txt pins numpy 2.2.6 but package/helper/transformation.py uses np.math (removed in NumPy 2), pinned numpy 1.26.4 and opencv-python 4.10.0.84; libtk8.6 for tkinter (slider.py imported by mujoco_parser.py); appnope (macOS-only) dropped; libgl1/libglib2.0-0 for opencv; notebooks' viewer loop replaced by a headless script
image_size: 1.45 GB
build_minutes: 2
work_minutes: 85
date: "2026-12-20"
---

## Summary

The repository releases the **Dynamic Human-to-Human Handover Dataset** of the ICRA 2025 paper
*Learning-based Dynamic Robot-to-Human Handover* (Kim, Kim, Pan, Lee, Choi; arXiv 2502.12602).
It holds 1,000 recorded handovers (ZED 2i body tracking of giver and receiver, OptiTrack object
pose, 30 Hz), MuJoCo assets and two notebooks that play the motions back in a MuJoCo viewer,
one of them with a UR5e following the object by inverse kinematics. The paper's trajectory
generation model (SPGP motion flows), the CoSpar fine-tuning and the robot controller are not
released.

The Docker image (CPU only, `--cpus=3`) checks the dataset against the paper's description
(it matches exactly), runs the R2H notebook logic headless with the authors' own `solve_ik`
(it works), and re-implements the paper's nonparametric trajectory generation from Eqs. 4-6 to
evaluate it with the Table I protocol. That re-implementation gives about three times the paper's
RMS error and does not beat a uniform-weight baseline, so the demo prints
`[demo] RESULT: FAIL` against the criterion set before the run. A post-hoc diagnostic shows that
the data supports errors of the paper's size: picking the best five training trajectories with
an oracle gives 43.5 mm (ID, fold 0). The gap comes from my similarity measure and its unstated
hyper-parameters, not from the data. **Result: partial.** The dataset and the released
code are verified, but Table I is not reproduced, because the paper's code is not released.

## Repository

- `data/whole_motions/` holds 1,000 pickles (`motion_normal_0..899`, `motion_variation_0..99`).
  Each is a dict with `pose_giver` and `pose_receiver` of shape (L, 34, 3) (ZED BODY_34),
  `pose_object` of shape (L, 3) and `quat_object` of shape (L, 4).
- `data/assets/` holds MuJoCo XMLs and meshes (`ur5e/handover_scene.xml`, `ur5e/floor_isaac_style.xml`).
- `notebooks/demo_h2h_motion_player.ipynb` and `demo_r2h_motion_player.ipynb` are GLFW viewer loops.
- `package/mujoco_usage/mujoco_parser.py` provides `MuJoCoParserClass` and `solve_ik`;
  `package/helper/` holds transformations, utilities and a Tk slider.
- `requirements.txt` holds pip pins (Python ≥ 3.11). There is no Dockerfile and no tests.
- The triage hint (Python + notebooks, no deep-learning framework) is correct. Nothing here
  trains a network. The paper's own model is a GP-based nonparametric method, and it is not in the repo.

## Steps

1. **Paper.** I downloaded arXiv 2502.12602 and extracted it with `pdftotext`. Target: Table I,
   RMS error (mm, mean ± std) between predicted and ground-truth giver trajectories, stratified
   10-fold, fixed seed, inducing rate 0.4: Ours ID 55.13 ± 2.48, OOD 61.83 ± 5.32; IAAL
   ID 55.10 ± 2.28, OOD 61.82 ± 4.82; ACT 67.57 / 71.04; BC-MLP 152.27 / 166.50. Dataset
   claims (Sec. IV-A.1, V-A.2): N = 1000, 900 ID and 100 OOD, 30 Hz capture.
2. **Pass criterion, fixed in `docker/trajgen_eval.py` before the first evaluation run.** All three must hold:
   (a) dataset: 1000 files = 900 ID + 100 OOD, consistent shapes, finite values, unit quaternions;
   (b) both MuJoCo scenes load headless and the R2H replay with `solve_ik` completes for 5 motions;
   (c) re-implemented method: ID RMS ≤ 2 × 55.13 = 110.3 mm, OOD ≤ 2 × 61.83 = 123.7 mm,
   OOD > ID, and lower ID error than a uniform-weight baseline.
3. **Dockerfile.** Base `python:3.11-slim-bookworm` (scipy 1.16 and ipython 9.4 in the pins need
   Python ≥ 3.11). I installed the authors' pins without `appnope` (macOS-only) and added
   scikit-learn 1.7.1 for `StratifiedKFold`. The first build failed on my own `chmod` because the
   scripts were not yet written; I wrote them and rebuilt.
4. **`ImportError: libtk8.6.so`.** `mujoco_parser.py` imports `slider.py`, which imports `tkinter`,
   and the slim image lacks Tk. Fix: `apt-get install libtk8.6`.
5. **`AttributeError: module 'numpy' has no attribute 'math'`** at `transformation.py:65`
   (`np.math.cos`, 9 uses in `package/`). NumPy 2 removed `np.math`, but `requirements.txt`
   pins `numpy==2.2.6`. The authors' `__pycache__` folders show they ran the code on CPython
   3.8–3.11, probably with an older NumPy. Fix: pin `numpy==1.26.4` and `opencv-python==4.10.0.84`
   (the 4.12 wheel requires NumPy 2). Upstream files are unchanged.
6. **Headless R2H replay (`docker/r2h_replay.py`).** This is the notebook's loop without the viewer.
   For each frame, the target is the object position minus 0.1 m in z, clipped to 0.5–0.828 m from the
   shoulder, with yaw facing the object. `solve_ik` runs from the previous solution. The script
   reports the TCP position error.
7. **Trajectory-generation re-implementation (`docker/trajgen_eval.py`).** Receiver pose: ZED
   joint 0 (pelvis) xy. Giver pose: object xyz (the paper uses the object as the giver's wrist).
   Each training trajectory has a FITC sparse GP flow x → ẋ with inducing points uniform in time
   (ratio 0.4); ratio 1.0, a full GP, stands in for IAAL. The distance follows Eq. 4 (mean of
   κ·d_cos + normalised variance), the similarity Eq. 5 (exp(−d)), and the prediction Eq. 6
   (top-K, closest-time alignment, truncation to the shortest, weights normalised to sum 1).
   Values the paper does not give, all my choices: RBF length scale 0.25 m, noise 0.1, κ = 1,
   K = 5, causal 5-frame velocity for the observed receiver, cosine term set to 0 below 0.05 m/s,
   predictions every 5 frames from frame 10, RMS over the whole predicted future, averaged per
   trajectory, mean ± std over the 10 folds. Baseline: the same alignment with uniform weights
   over all training trajectories.
8. **Full demo run** (16 min 14 s wall time on 3 CPUs). Criteria (a) and (b) pass;
   (c) fails (see Result).
9. **Post-hoc diagnostic** (`docker/diag_horizon_oracle.py`, fold 0 only, run after the FAIL; the
   criterion was not changed). It compares RMS by prediction horizon for the top-K similarity, the
   uniform baseline, an *oracle* top-5 (chosen by the true future error, an upper bound for this
   prediction form) and a same-time nearest-position top-5.
10. Cleanup: I removed my two intermediate images by ID and left no containers.

## Result

Demo output (from the run logs):

```
[stats] files: 1000  ID (normal): 900  OOD (variation): 100
[stats] normal   : frames 69/123/247 (min/median/max), mean duration 4.13 s at 30 Hz, receiver path 3.43 m at 0.84 m/s, object path 2.12 m
[stats] variation: frames 109/176/302 (min/median/max), mean duration 6.10 s at 30 Hz, receiver path 4.69 m at 0.77 m/s, object path 2.33 m
[stats] integrity problems: 0
[stats] CHECK: PASS
[replay] H2H scene loaded: 1 bodies
[replay] R2H scene loaded: 21 bodies, 12 joints
[replay] motion_normal_340.pkl    149 frames  TCP error mean 0.4 mm max 5.9 mm  <1 cm: 100%  clipped targets: 18  max joint step 0.054 rad  0.6 ms/frame
[replay] motion_normal_375.pkl     93 frames  TCP error mean 0.7 mm max 6.1 mm  <1 cm: 100%  clipped targets: 12  max joint step 0.098 rad  0.7 ms/frame
[replay] motion_normal_558.pkl    106 frames  TCP error mean 0.7 mm max 4.6 mm  <1 cm: 100%  clipped targets: 19  max joint step 0.070 rad  0.7 ms/frame
[replay] motion_normal_670.pkl    169 frames  TCP error mean 0.4 mm max 6.0 mm  <1 cm: 100%  clipped targets: 11  max joint step 0.066 rad  0.5 ms/frame
[replay] motion_normal_861.pkl     83 frames  TCP error mean 0.5 mm max 5.8 mm  <1 cm: 100%  clipped targets: 7  max joint step 0.079 rad  0.7 ms/frame
[replay] frames with TCP within 1 cm of the (clipped) target: 100.0%
[replay] CHECK: PASS
[trajgen] 1000 trajectories (900 ID, 100 OOD); stratified 10-fold, seed 0; K=5, kappa=1.0, l=0.25 m
[trajgen] Ours (SPGP, inducing ratio 0.4)                            ID 155.73 +-  5.34 mm   OOD 265.21 +- 33.29 mm
[trajgen] Baseline: uniform weights over all training trajectories   ID 156.02 +-  4.12 mm   OOD 224.81 +- 18.84 mm
[trajgen]   timing ratio 0.4: GP fit 0.7 s for 1000 trajectories, similarity to all 1000 trajectories 1.50 ms per observed frame
[trajgen] Full GP (IAAL-like, ratio 1.0)                             ID 155.73 +-  5.34 mm   OOD 265.22 +- 33.28 mm
[trajgen]   timing ratio 1.0: GP fit 2.9 s for 1000 trajectories, similarity to all 1000 trajectories 4.27 ms per observed frame
[trajgen] paper Table I (Ours): ID 55.13 +- 2.48 mm, OOD 61.83 +- 5.32 mm; IAAL: ID 55.10 +- 2.28, OOD 61.82 +- 4.82
[trajgen] criterion (ID <= 110.3 mm, OOD <= 123.7 mm, OOD > ID, beats uniform baseline): FAIL
[demo] RESULT: FAIL
```

| Quantity | Paper | This replication |
| --- | --- | --- |
| Motions (ID / OOD) | 1000 (900 / 100), Sec. V-A.2 | 1000 (900 / 100) |
| Capture rate | 30 Hz | 30 Hz (README); mean ID duration 4.13 s |
| Table I RMS, Ours (SPGP 0.4), ID | 55.13 ± 2.48 mm | 155.73 ± 5.34 mm (own re-implementation) |
| Table I RMS, Ours, OOD | 61.83 ± 5.32 mm | 265.21 ± 33.29 mm |
| Table I RMS, IAAL (full GP), ID / OOD | 55.10 ± 2.28 / 61.82 ± 4.82 mm | 155.73 ± 5.34 / 265.22 ± 33.28 mm (full-GP variant) |
| SPGP vs full GP | nearly equal error, SPGP faster (Fig. 4) | equal error; similarity 1.50 vs 4.27 ms per frame against all 1000 trajectories |

Post-hoc diagnostic, fold 0 (90 ID and 10 OOD test trajectories), RMS in mm (from the run logs):

| Selection | current frame ID / OOD | 1 s horizon ID / OOD | full future ID / OOD |
| --- | --- | --- | --- |
| top-5 by similarity (Eqs. 4-6) | 87.5 / 107.1 | 112.8 / 153.8 | 154.3 / 310.9 |
| uniform over all training | 113.9 / 145.8 | 149.0 / 211.9 | 165.4 / 262.5 |
| oracle top-5 (true error) | 39.4 / 84.0 | 37.8 / 87.3 | 43.5 / 86.5 |
| same-time nearest position top-5 | 91.7 / 109.6 | 121.7 / 158.1 | 170.6 / 327.9 |

The similarity selection helps at short horizons (87.5 vs 113.9 mm on the current frame) but not
over the full future. An oracle choice of the same form reaches 43.5 mm, below the paper's 55 mm.
The paper's error level is therefore attainable with this prediction format, and my similarity
measure is the weak part.

The evaluation is deterministic (fixed fold seed, no sampling). Steps (a) and (b) ran twice, in
the standalone step test and in the full demo, with identical output. The fold-0 diagnostic
recomputes the top-K full-horizon ID error as 154.3 mm, consistent with the 10-fold mean of
155.7 mm. I did not repeat the 16-minute 10-fold evaluation.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/hyeonseong-kim98__dynamic_handover_dataset.git
cd hyeonseong-kim98__dynamic_handover_dataset
docker build --progress=plain -t osrr/hyeonseong-kim98__dynamic_handover_dataset:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/hyeonseong-kim98__dynamic_handover_dataset:demo
# optional post-hoc diagnostic (fold 0, about 5 min):
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/hyeonseong-kim98__dynamic_handover_dataset:demo \
  python3 docker/diag_horizon_oracle.py
```

`DEMO_OUT=<dir>` (with a mounted volume) keeps the JSON results; `DEMO_REPLAY_MOTIONS` and
`DEMO_SEED` change the replay count and the fold seed. The data are bundled in the repository; nothing is downloaded.

## Limitations / notes

- **The paper's method is not released.** Table I numbers come from my re-implementation, so
  differences may be mine. These details are not given in the paper, and my guesses for them may
  explain the threefold gap: the GP kernel and its hyper-parameters, κ, K, the prediction horizon
  and the frames over which RMS is computed, whether coordinates are relative to the receiver
  ("the global base is fixed at the receiver xy pose", Sec. IV-A.1), velocity smoothing, and
  whether the full future is compared. All of these are open questions, not confirmed causes.
- BC-MLP and ACT (Table I baselines) are neural networks and were not trained (out of scope).
  Fig. 3 (sample efficiency) and Fig. 4 (timing vs inducing rate) were not reproduced, apart from
  the single timing comparison above.
- The user study (Sec. V-B, eight participants, real UR5e with impedance control and CoSpar
  tuning) needs hardware and people and is not replicable here.
- `requirements.txt` is inconsistent with the code (NumPy 2.2.6 vs `np.math`); the image pins
  NumPy 1.26.4. The notebooks' GLFW viewer loops were not run; their non-viewer logic was run
  through `r2h_replay.py`. In the R2H replay, 7–19 targets per motion were clipped to the arm's
  reach (0.5–0.828 m), as in the notebook. The 100 % within-1-cm figure is measured against the
  clipped target.
- CPU only; no GPU is used or needed. The image runs as non-root user `demo` (uid 1000).
  Builds used at most 3 jobs (`MAKEFLAGS=-j3`; pip wheels only), and every run used `--cpus=3`.

## Reviewer note (2026-12-20)
- **Checks:**
  - The run logs end with `[demo] RESULT: FAIL`, under a criterion fixed beforehand.
  - requirements.txt:34 pins numpy==2.2.6, while package/helper/transformation.py:65 uses `np.math.cos`, which NumPy 2 removed. The fix is real.
- **Partial is right:**
  - The released dataset checks out: 1000 motions, 900 ID and 100 OOD.
  - The authors' IK replay works.
  - Table I was attempted with our own re-implementation of Eqs. 4-6, because the trajectory generator is not released. It misses the paper by about 3x and does not beat the uniform baseline.
  - The oracle diagnostic was added after the FAIL and is only informative.
- **For upstream:** the Table I miss reflects our re-implementation, not the authors' code. Present it as such, with a polite request for the generator code or its parameters.

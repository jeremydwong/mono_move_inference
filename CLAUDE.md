# PhysHMR — working notes (Claude)

Physics-based human motion reconstruction. The original inference path runs in
**Isaac Gym (NVIDIA + Linux only)**. Our work builds a portable path (Apple MPS /
MuJoCo, no NVIDIA) and an eventual real-time pipeline (see `docs/REALTIME.md`).

## Environment
- Python env: **uv venv at `.venv`** (py3.10, torch 2.4.1 w/ MPS, mujoco, open3d,
  scipy, opencv, matplotlib, joblib, gdown). NOT the old `~/.julia` conda env.
- Scratch/test harness (single fixed command, writes to a file):
  `/Users/jeremy/Git/physhmr/.venv/bin/python /Users/jeremy/Git/physhmr/tests_scratch.py`
  → output to `tests_scratch_out.txt`. Both gitignored.
- Branch `mps-cross-platform`; pushed to remote `mine`
  (github.com/jeremydwong/mono_move_inference). `origin` = upstream fengq1a0 (no write).

## Assets in place
- Policy checkpoint: `output/HumanoidIm/BC+RL+kp2d_mixed_rerun/Humanoid_00067500.pth` (234 MB).
- Reference motion: `data/eval/AIST++_test.pkl` (1.34 GB, 3233 clips; working clip
  `gLH_sBM_c01_d18_mLH2_ch06_00000`, 100 frames @ 30 fps).
- MuJoCo humanoid: `phc/data/assets/mjcf/smpl_humanoid.xml` (24 bodies, 69 **torque**
  actuators gear=1, dt 2 ms; per-joint PD gains live in each joint's `user` field [kp,kd]).
- SMPL/SMPLX `.pkl` models: NOT present (login-gated); only needed for smplx mesh
  render, not the MuJoCo path.

## What works (verified)
- `phc/utils/device.py` portable device select (cuda > mps > cpu).
- `scripts/visualize.py` runs on MPS for `--eval`/`--save_mesh`; video render blocked
  on macOS (Open3D Filament/EGL).
- **Trained policy loads + forward-runs on MPS, zero Isaac Gym.** Form: AMP MLP actor,
  obs **924** → hidden `[2048,1536,1024,1024,512,512]` SiLU → `mu` 69; `sigma` fixed
  (`exp(-2.9)≈0.055`, state-independent); obs normalized by `running_mean_std` (in ckpt).
  Action 69 = **PD targets** (isaac_pd), not torques. obs_v=358 task = "kp2d+rotation";
  total 924 = self_obs + task_obs. controlFrequencyInv=2 → 30 Hz control.
- MuJoCo: contact demo, kinematic playback of reference, and **RFC physics-tracking**
  (`docs/media/physhmr_physics_tracked.mp4`). RFC = external root wrench carrying ~66%
  of body weight → an *assist*, not real balance. Real balance needs the policy.
- Reference decode: `pose_quat[t,k]` (xyzw, local) → scipy euler `'XYZ'` → 3 hinge angles
  per body (joint order = actuator/body DFS order); root = `root_trans_offset[t]` +
  `pose_quat[t,0]` (→ wxyz). Ground motion by a constant z-offset (feet ≈ floor).

---

# NEXT MILESTONE: close the loop — run the real policy in MuJoCo (oracle-validated)

Goal: replace the RFC assist with the **trained policy** so the humanoid balances and
tracks the dance under `mj_step` with no cheat. The policy is just `μ: ℝ⁹²⁴ → ℝ⁶⁹` (we
have it). The work is rebuilding the **924-d observation** and the **action→PD→torque**
path off Isaac Gym, with every block validated against a ground-truth **oracle**.

## Why an oracle (not just "read the docs")
The obs recipe IS documented — in code (`humanoid_im.py`, `humanoid.py`,
`motion_lib_smpl.py`) — but it's Isaac-Gym-tensor-bound and full of undocumented
conventions (coordinate frames, 6D-vs-exp-map rotation, body ordering, velocity frames,
normalization). Reading the recipe ≠ verifying our reconstructed 924-number vector
matches bit-for-bit. A subtly wrong obs → out-of-distribution input → garbage actions →
falls, with **no localization** of which block is wrong. A one-time Isaac Gym dump gives
ground truth so we validate each block to ~1e-4 and *diff* bugs instead of guessing.
(Standard practice: test vectors for reimplementing any numeric pipeline.)

## THE ORACLE CHECK — run on the NVIDIA box (Windows → WSL2-Ubuntu, or native Linux)
Prereq: NVIDIA GPU (Pascal+, ≥8 GB). **RTX 40-series/older = clean; RTX 50-series
(Blackwell) may need torch/CUDA version juggling and could exceed Isaac Gym's bundled
kernels.** First thing: `nvidia-smi` → record GPU + driver. Up-to-date driver/CUDA is
fine (backward compatible; the pinned torch wheel bundles its own runtime).

1. Set up Isaac Gym per README: conda py3.8, `torch==2.4.1+cu121`, `pip install -e isaacgym/python`,
   patch `np.float`→`np.float32` (torch_utils.py:135), `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:...`.
2. Patch logging into the eval player (`phc/learning/im_amp_players.py`) + env step to
   dump, for **ONE clip at `env.num_envs=1`**, per timestep:
   - raw obs (pre-norm) AND normalized obs (the 924 vector into the policy)
   - action (69) out
   - applied DOF torques
   - full state: root pos/quat, all body xpos/xquat, DOF pos/vel
   → save `oracle_<clip>.npz` with arrays `[T, ...]`.
3. (Optional) also run the real pipeline for genuine outputs:
   `bash scripts/test.sh data/eval/AIST++_test.pkl`.
4. Copy `oracle_*.npz` back to the Mac. After this, **no more GPU needed.**

## Then (offline on the Mac, gated each step)
- **P1** Read obs code → exact 924-d byte-map (index range → meaning → source).
- **P2** Reimplement self-obs from MuJoCo state; **gate**: matches oracle self-obs slice ~1e-4.
- **P3** Reimplement task-obs (reference target + kp2d/img_feat); **gate** vs oracle.
- **P4** Apply `running_mean_std`; **gate** vs oracle normalized obs.
- **P5** Action μ(69) → PD targets → torques (isaac_pd, per-joint kp/kd, 30 Hz decimation);
  **gate**: our action == oracle action given oracle obs; then torques match.
- **P6** Close loop in MuJoCo (`obs→μ→PD→mj_step→recompute obs→repeat`), **RFC removed**;
  compare trajectory to oracle (early steps track; success = balances + tracks the dance).
- **P7** Sim-to-sim tuning (timestep, `solref`/`solimp`, kp/kd, `condim`/friction, the
  2 cm vs 1 mm contact margin) to shrink the PhysX↔MuJoCo gap; validate on foot-slide/accel.
  Short MuJoCo policy fine-tune only if zero-shot transfer is insufficient.

## Watch list (most likely bugs)
Rotation encoding (6D vs exp-map vs quat), body ordering (SMPL vs MUJOCO), the root
**heading-only** frame convention, MuJoCo `cvel` velocity frames, kp2d scaling, whether
`img_feat(512)` is in the policy obs or only the AMP discriminator, PhysX→MuJoCo contact gap.

## Division of labor
NVIDIA box = ground-truth oracle + (optional) real pipeline. Mac/MuJoCo = development +
real-time target. Once the oracle `.npz` is captured, the rest is Mac-side.

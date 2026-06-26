# PhysHMR

This repository contains the official implementation of **PhysHMR**, a physics-based human motion reconstruction framework from monocular videos.

PhysHMR converts image features extracted by [GVHMR](https://github.com/zju3dv/GVHMR) into physically plausible human motion using reinforcement learning in a physics simulator ([Isaac Gym](https://developer.nvidia.com/isaac-gym)). It is built on top of the [PHC](https://github.com/ZhengyiLuo/PHC) framework.

---

## Platform support

PhysHMR has two halves with very different hardware needs:

| Stage | Script | Needs Isaac Gym? | Runs on |
|---|---|---|---|
| **Inference** (physics RL rollout) | `scripts/test.sh` | **Yes** | **Linux + NVIDIA GPU + CUDA only** |
| **Evaluation** (metrics vs GT) | `scripts/visualize.py --eval` | No | Linux / **macOS (MPS)** / Windows |
| **Mesh export** (PLY) | `scripts/visualize.py --save_mesh` | No | Linux / **macOS (MPS)** / Windows |
| **Video render** | `scripts/visualize.py` (default) | No | Linux / Windows (Open3D offscreen) — **not macOS** |

> **Isaac Gym is NVIDIA/Linux-only.** It ships as precompiled x86_64-Linux binaries bound to
> CUDA + NVIDIA PhysX-GPU. There is **no macOS/Apple-Silicon build and no Windows build** of
> Isaac Gym Preview (a VM/container does not help — it still needs an NVIDIA GPU to pass
> through). So the **inference** step must run on a Linux machine with an NVIDIA GPU (local or
> cloud). The **evaluation, mesh-export, and SMPL/render** code is Isaac-Gym-free and runs on
> Apple Silicon (MPS), CPU, or NVIDIA — pick the backend with `--device auto` (default;
> resolves `cuda > mps > cpu`).
>
> See [`docs/REALTIME.md`](docs/REALTIME.md) for why inference doesn't actually *need* Isaac
> Gym (only training/batched-eval does) and a roadmap to a portable, real-time pipeline.

### Device selection (all platforms)

The Isaac-Gym-free tools use a portable device layer (`phc/utils/device.py`). Pass
`--device auto|cuda|mps|cpu`; `auto` prefers CUDA, then Apple MPS, then CPU, and any explicit
choice falls back gracefully if unavailable. On macOS, `PYTORCH_ENABLE_MPS_FALLBACK=1` is set
automatically so unimplemented Metal ops fall back to CPU instead of crashing.

---

## Setup

### 1. Create conda environment

```bash
conda create -n physhmr python=3.8 -y
conda activate physhmr
```

Then install PyTorch for your platform — **the `--index-url .../cu121` is CUDA-only and must
be dropped on macOS** (there is no CUDA wheel for Mac; the default wheel includes MPS):

```bash
# Linux / Windows with NVIDIA GPU (required for the Isaac Gym inference step):
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# macOS (Apple Silicon, MPS) — no index-url, default wheel has Metal/MPS support:
pip install torch==2.4.1 torchvision==0.19.1

# CPU-only (any OS):
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
```

Then the rest of the dependencies:

```bash
pip install -r requirements.txt
```

> **macOS note:** the full `requirements.txt` targets the Isaac Gym pipeline (`rl-games`,
> `gym`, `SMPLSim`, etc.) and is not needed just to run evaluation/visualization on a Mac. For
> the Isaac-Gym-free subset you only need: `torch`, `numpy<2`, `smplx`, `open3d`,
> `opencv-python`, `tqdm`, `scipy`, `chumpy`. Also note `open3d` **must be imported before
> `torch`** on macOS (the scripts already do this) — the reverse order segfaults due to
> conflicting bundled OpenMP runtimes.

### 2. Install Isaac Gym

Download from https://developer.nvidia.com/isaac-gym, then:

```bash
cd isaacgym/python
pip install -e .
cd ../..
```

Fix NumPy compatibility:
```
File: isaacgym/python/isaacgym/torch_utils.py
Line 135: replace np.float with np.float32
```

Add to your shell config (required for Isaac Gym):
```bash
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH"
```

### 3. Download SMPL models

Download from [SMPL](https://smpl.is.tue.mpg.de/) (v1.1.0) and [SMPLX](https://smpl-x.is.tue.mpg.de/) (v1.1). Rename and place in `data/smpl/`:

```
data/smpl/
  SMPL_FEMALE.pkl
  SMPL_NEUTRAL.pkl
  SMPL_MALE.pkl
  SMPLX_FEMALE.pkl
  SMPLX_NEUTRAL.pkl
  SMPLX_MALE.pkl
```

### 4. Download pretrained models and data

```bash
bash download_data.sh
```

This downloads:
- PHC teacher checkpoints (`output/HumanoidIm/phc_3/`, `phc_comp_3/`)
- PhysHMR trained model (`output/HumanoidIm/BC+RL+kp2d_mixed_rerun/`)
- Test data (`data/eval/`)
- J_regressor (`data/J_regressor.npy`)

---

## Inference

> **Requires a Linux machine with an NVIDIA GPU** (this is the Isaac Gym physics rollout — see
> [Platform support](#platform-support)). It will not run on macOS or Windows. The output is
> written to `export/<dataset>/*.npz`, which the evaluation/visualization tools below then
> consume (and those *do* run on macOS/MPS).

Run PhysHMR on test data:

```bash
bash scripts/test.sh data/eval/AIST++_test.pkl
```

---

## Evaluation

### 1. Prepare AIST++ ground truth

Download **Motion Data Only** and **Camera Data Only** from the [AIST++ dataset page](https://google.github.io/aistplusplus_dataset/download.html). Extract and place them as:

```
data/AIST++/
  motions/          # .pkl files (e.g. gBR_sBM_cAll_d04_mBR0_ch01.pkl)
  cameras/
    mapping.txt
    setting1.json
    setting2.json
    ...
```

Then generate GT SMPL parameters:

```bash
python scripts/gen_gt_from_aist.py
```

This produces `data/gt/GT_AIST++/` with one `.npz` per clip, matching the clips in `data/eval/AIST++_test.pkl`.

### 2. Run evaluation

```bash
python scripts/visualize.py export/AIST++_test/ --eval --gt_path data/gt/GT_AIST++
```

---

## Visualization

Render result videos:

```bash
# Single sequence
python scripts/visualize.py export/AIST++_test/gLH_sBM_c01_d18_mLH2_ch06_00000.npz

# All sequences in a directory
python scripts/visualize.py export/AIST++_test/

# Save PLY meshes (works on macOS/MPS)
python scripts/visualize.py export/AIST++_test/ --save_mesh --no_video
```

> **macOS:** video rendering uses Open3D's offscreen renderer, which depends on Filament/EGL
> headless and is **not available on macOS** (the script raises a clear message pointing you to
> the alternatives). On a Mac, use `--save_mesh` to export PLY meshes or `--eval` for metrics
> (both run on MPS), or render videos on a Linux/Windows machine. All commands accept
> `--device auto|cuda|mps|cpu`.

---

## References

This project is built on top of:

- [PHC](https://github.com/ZhengyiLuo/PHC) (BSD 3-Clause Clear License, see `THIRD_PARTY_LICENSES/`)
- [Isaac Gym](https://developer.nvidia.com/isaac-gym)
- [GVHMR](https://github.com/zju3dv/GVHMR)
- [TRAM](https://github.com/yufu-wang/tram)

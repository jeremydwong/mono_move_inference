# Speculation: Running PhysHMR in Real Time

*Status: design speculation, not an implemented feature. Numbers are order-of-magnitude
estimates grounded in this repo's configs and the known cost of the upstream models.*

## 1. TL;DR / verdict

The physics-and-policy half of PhysHMR is **already far faster than real time**. The
controller is a 6-layer MLP (`[2048, 1536, 1024, 1024, 512, 512]`, obs `358` → action
`~69`) plus a PNN teacher, and the simulator steps a *single* humanoid. Neither is the
problem.

Real-time PhysHMR is bottlenecked by two things that have nothing to do with the physics:

1. **Perception** — the GVHMR + TRAM + ViTPose front-end that turns raw video into the
   `img_feat` / `kp2d` / `camera` inputs this repo consumes. This is where ~all the FLOPs
   and ~all the latency live.
2. **Architecture** — the repo is written for **throughput** (3072 parallel envs sweeping
   a dataset), not **latency** (one live stream, answer-before-the-next-frame). Those are
   different programs.

A realistic target of **30 fps streaming with ~150–300 ms of glass-to-pose latency** is
achievable on a single modern GPU with engineering effort (causal perception + a streaming
controller + a single-agent sim). **Sub-50 ms "interactive" latency** is a research project.
Truly **zero NVIDIA dependency** (e.g. Apple-Silicon-only) is possible *for deployment*
because inference needs neither Isaac Gym nor CUDA — only training and the current batched
evaluator do.

## 2. What the pipeline actually is

```
            ┌─────────── PERCEPTION (heavy, external repos) ───────────┐
 video ───► │ GVHMR  → img_feat (pred_context), SMPL params, ViTPose   │
            │ TRAM   → camera trajectory (SLAM), HPS / 2D keypoints     │
            └──────────────────────────┬───────────────────────────────┘
                                        │  preprocess_physhmr.py (fuse + Y-up→Z-up)
                                        ▼
            ┌──────────── CONTROL (this repo, cheap) ──────────────────┐
 per 1/30s  │ obs(358) ─► policy MLP+PNN ─► action(~69) ─► PD targets   │
            │           ▲                                  │           │
            │           └──────── physics state ◄── PhysX step (1/60s) │
            └──────────────────────────┬───────────────────────────────┘
                                        ▼
                            SMPL pose / mesh  (visualize.py: SMPL fwd + render)
```

Timing facts pulled from the configs:

| Quantity | Value | Source |
|---|---|---|
| Physics step | 1/60 s, 2 substeps | `sim/default_sim.yaml` |
| Control decimation | 2 → **30 Hz policy** | `control/default_control.yaml`, `env_im.yaml` (`controlFrequencyInv: 2 # 30 Hz`) |
| Motion / video fps | 30 | `preprocess_physhmr.py` (`'fps': 30`) |
| Eval batch | 512 (test.sh) … 3072 (env default) envs | `scripts/test.sh`, `env/env_im.yaml` |
| Policy net | MLP `[2048,1536,1024,1024,512,512]` + PNN | `learning/im_big.yaml` |

So the **real-time clock is 33.3 ms/frame** (30 fps). Everything below is measured against
that budget.

## 3. Where the time goes (frame budget)

Rough single-stream estimates on a single high-end NVIDIA GPU (e.g. RTX 4090). These are
*latency* numbers for one frame, not dataset throughput.

| Stage | What it is | Est. latency / frame | Notes |
|---|---|---|---|
| Decode + crop + ViTPose | 2D keypoints | ~5–15 ms | ViT-based; detector + pose |
| GVHMR feature (`pred_context`) | image-conditioned transformer | ~15–40 ms | the dominant perception cost; **bidirectional today** |
| TRAM camera | SLAM / bundle adjustment | ~10–50 ms+ | **global optimization today — not causal** |
| Preprocess / coord transform | numpy/scipy | <2 ms | trivial |
| Policy forward (MLP+PNN) | obs→action | **<1 ms GPU, ~1–3 ms CPU** | negligible |
| Physics step (1 agent) | PhysX / MuJoCo, 2 substeps | **<1 ms** | one humanoid steps ≫ real time |
| SMPL forward + render | mesh / video | ~3–10 ms | optional; only if visualizing |

The two perception rows dominate. The PhysHMR-specific rows (policy + physics) together are
**well under 2 ms** — they could run 500× per real-time second. This is the key insight:
**making PhysHMR real-time is almost entirely about making perception real-time and
streaming-shaped**, plus removing the batch-evaluation scaffolding.

## 4. The five hard problems

### 4.1 Perception is the bottleneck (and it's upstream)
GVHMR, TRAM, and ViTPose are separate, heavy models living in other repos. PhysHMR consumes
their *outputs*. Any real-time effort is really "real-time GVHMR/TRAM" + "a streaming
controller." Distillation, quantization (fp16/int8), input downscaling, and skipping TRAM's
global camera in favor of a lightweight VIO/IMU or a fixed camera are the levers here.

### 4.2 Causality / look-ahead latency
Both GVHMR (bidirectional temporal transformer over a clip) and TRAM (camera SLAM with
global bundle adjustment) **use future frames**. A streaming system can't. Options, in
increasing order of difficulty:
- **Fixed look-ahead buffer** (e.g. 5–10 frames): simplest; adds 165–330 ms latency but keeps
  quality. Probably the pragmatic first version.
- **Causal/online variants** of the perception models (windowed attention, causal masking,
  online SLAM): less latency, some accuracy loss, requires retraining.
- **Predict-and-correct**: run the controller on a causal estimate, correct when the
  smoothed estimate arrives. More moving parts.

### 4.3 Isaac Gym is a deployment liability, not an inference need
Isaac Gym exists in this repo to run **thousands of parallel envs for training and batched
eval** on CUDA. A live system tracks **one** person. A single humanoid in PhysX-CPU, MuJoCo
(already in `requirements.txt`, runs on Mac/Windows/Linux with no NVIDIA GPU), or Isaac Gym
with `num_envs=1` steps far faster than 30 Hz. **Swapping the sim backend for inference is
the single highest-leverage change for portability** — it removes the NVIDIA/Linux
requirement from the *deployed* path entirely. The catch: the policy was trained against
Isaac Gym's PhysX contact dynamics, so a MuJoCo port needs careful matching of gains, contact
params, and the observation construction, and should be validated against the Isaac Gym
reference rollouts before trusting it.

### 4.4 Throughput → latency re-architecture
`im_amp_players.py` is built around `num_envs` motions in lockstep: it fills big buffers,
waits for the whole batch to terminate, then exports. A streaming server instead needs:
- a persistent single-env sim that never resets between clips,
- a per-frame `observe → act → step` loop with no batch barrier,
- a ring buffer feeding the controller from the perception stream,
- back-pressure handling when perception falls behind the 33 ms clock (drop/duplicate
  policy steps, or slow playback).

### 4.5 The controller's input assumptions
The policy obs (`obs_v=358`) is built from `img_feat`, `kp2d`, and the tracked reference. In
batch eval the whole sequence is known up front (scale normalization in
`preprocess_physhmr.py` uses the full clip's betas; coordinate transforms assume the full
trajectory). A streaming version needs **online estimates** of scale/shape and an incremental
coordinate frame, or it must accept a short warm-up before output stabilizes.

## 5. A staged roadmap

**Stage 0 — Decouple inference from Isaac Gym (portability win, no real-time yet).**
Extract a single-agent inference path: load the policy, run it against a MuJoCo (or PhysX-CPU)
single humanoid, reproduce the exported `.npz`. Validate numerically against the Isaac Gym
output on a few clips. This alone makes the *inference* run on Apple Silicon / Windows
without an NVIDIA GPU.

**Stage 1 — Streaming controller, offline perception.**
Pre-compute GVHMR/TRAM for a clip, then feed the controller frame-by-frame through a
streaming loop instead of the batch evaluator. Confirm the live loop holds 30 Hz with margin
(it will — the policy+sim are sub-2 ms). This proves the latency-shaped architecture.

**Stage 2 — Look-ahead-buffered live perception.**
Run GVHMR/TRAM/ViTPose live on a webcam with a small fixed look-ahead buffer (Section 4.2).
Accept ~150–300 ms latency. This is the first genuinely "real-time" demo.

**Stage 3 — Squeeze perception.**
Causal model variants, fp16/int8, lower input resolution, drop or replace TRAM's global
camera, pipeline the stages across devices (perception on GPU, controller on CPU) so they
overlap. Target: shrink latency toward 50–100 ms.

**Stage 4 — Edge / Apple-Silicon-only.**
With Stage 0's sim swap and Stage 3's lighter perception, run end-to-end on an M-series Mac
(GVHMR/ViTPose/TRAM on MPS, controller + MuJoCo on CPU). Plausibly real-time at reduced
resolution; needs measurement.

## 6. Hardware targets

| Target | Perception | Controller + sim | Outlook |
|---|---|---|---|
| Desktop NVIDIA (4090-class) | GPU, fp16 | GPU or CPU | 30 fps with look-ahead latency — most achievable |
| Apple Silicon (M3/M4) | MPS | CPU + MuJoCo | Real-time at reduced res after Stage 0+3; **no Isaac Gym/CUDA needed** |
| Edge (Jetson) | int8/distilled | CPU + MuJoCo | Hardest; needs Stage 3 squeezing |

Note: this repo already ships a portable device layer (`phc/utils/device.py`,
`cuda > mps > cpu`) used by the simulator-free code (`visualize.py`). The controller's tiny
MLP runs comfortably on MPS or CPU; only the legacy *batched* evaluator is CUDA-bound.

## 7. Honest bottom line

- **Physics & policy:** not the problem — already real-time by ~20–50×.
- **Perception:** the whole game; inherited from GVHMR/TRAM/ViTPose; needs causal +
  quantized variants to get latency down.
- **Isaac Gym:** unnecessary for *inference*; replacing it with MuJoCo/PhysX-CPU is what
  frees real-time deployment from NVIDIA hardware.
- **Effort:** Stage 0–1 is a focused engineering project (weeks). A polished low-latency live
  demo (Stage 2–3) is a quarter-scale effort. Sub-50 ms interactive is research.

The most valuable first step is **Stage 0** — it's the same change that makes the rest of this
project run on your Mac and later on Windows, and it's a prerequisite for every real-time
stage that follows.

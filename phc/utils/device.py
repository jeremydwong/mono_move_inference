"""
Portable torch device selection for PhysHMR.

This module intentionally has NO heavy imports (no isaacgym, no smplx, etc.)
so it can be imported from any context — including the Mac/MPS code paths that
must never touch Isaac Gym.

Selection order when ``prefer`` is "auto" (the default):
    1. CUDA   (NVIDIA GPU -- Linux or Windows)
    2. MPS    (Apple Silicon, macOS 12.3+)
    3. CPU    (everything else / fallback)

CUDA is preferred over MPS on purpose: where an NVIDIA GPU exists it is by far
the fastest target, and it is the only device the full Isaac Gym pipeline can
use. MPS is the right choice on Apple Silicon for the simulator-free code
(SMPL forward, rendering, evaluation).

Usage:
    from phc.utils.device import get_device, resolve_device
    device = get_device()                 # auto: cuda > mps > cpu
    device = get_device("mps")            # force a specific backend
    device = get_device(args.device)      # honor a CLI flag, validate availability
"""
import os
import platform


def _torch():
    import torch
    return torch


def mps_available():
    """True only on a Mac whose torch build + OS support the MPS backend."""
    torch = _torch()
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    if mps is None:
        return False
    try:
        return bool(mps.is_available())
    except Exception:
        return False


def cuda_available():
    torch = _torch()
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(prefer="auto"):
    """Return the *string* name of the device to use ("cuda" / "mps" / "cpu").

    ``prefer`` may be:
      - "auto" / None : pick the best available backend (cuda > mps > cpu)
      - "cuda" / "cuda:N" / "mps" / "cpu" : use it if available, otherwise warn
        and fall back through the auto order. This means a script defaulting to
        "cuda:0" will Just Work on a Mac (-> mps) or a CPU-only box (-> cpu)
        without the caller special-casing anything.
    """
    if prefer is None:
        prefer = "auto"
    prefer = str(prefer).lower()

    if prefer == "auto":
        if cuda_available():
            return "cuda"
        if mps_available():
            return "mps"
        return "cpu"

    base = prefer.split(":")[0]
    if base == "cuda":
        if cuda_available():
            return prefer  # keep an explicit device index like "cuda:1"
        fallback = "mps" if mps_available() else "cpu"
        print(f"[device] '{prefer}' requested but CUDA is unavailable -> using '{fallback}'.")
        return fallback
    if base == "mps":
        if mps_available():
            return "mps"
        fallback = "cuda" if cuda_available() else "cpu"
        print(f"[device] 'mps' requested but it is unavailable -> using '{fallback}'.")
        return fallback
    if base == "cpu":
        return "cpu"

    # Unknown string: fall back to auto rather than crashing.
    print(f"[device] unrecognized device '{prefer}' -> auto-selecting.")
    return resolve_device("auto")


def get_device(prefer="auto"):
    """Like :func:`resolve_device` but returns a ``torch.device``.

    Also enables the MPS CPU-fallback for ops not yet implemented on Metal,
    so SMPL/render/eval code does not hard-crash on a missing kernel. Set
    PHYSHMR_NO_MPS_FALLBACK=1 to opt out.
    """
    torch = _torch()
    name = resolve_device(prefer)
    if name == "mps" and not os.environ.get("PHYSHMR_NO_MPS_FALLBACK"):
        # Must be set before the first unsupported op dispatches; setting it
        # here is fine for the simulator-free entry points that call get_device
        # up front.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return torch.device(name)


def describe():
    """Human-readable one-liner about the selected backend, for logging."""
    torch = _torch()
    name = resolve_device("auto")
    detail = ""
    if name == "cuda":
        try:
            detail = f" ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
    elif name == "mps":
        detail = f" (Apple {platform.machine()})"
    return f"torch {torch.__version__} on {platform.system()} -> device '{name}'{detail}"

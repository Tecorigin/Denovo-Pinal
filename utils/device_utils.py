"""Unified accelerator helpers supporting NVIDIA CUDA, Tecorigin SDAA (T100), and CPU."""

import contextlib
import inspect
import os
import platform
import sys
import types
from typing import Any, Optional

import torch

try:
    import torch_sdaa  # noqa: F401
except ImportError:
    torch_sdaa = None


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def is_cuda_available() -> bool:
    return bool(hasattr(torch, "cuda") and torch.cuda.is_available())


def is_sdaa_available() -> bool:
    return bool(hasattr(torch, "sdaa") and torch.sdaa.is_available())


def get_device() -> str:
    """Return the active compute device string (respects ``PINAL_DEVICE`` override)."""
    override = os.environ.get("PINAL_DEVICE", "").strip()
    if override:
        backend = override.split(":", 1)[0]
        if backend not in ("cpu", "cuda", "sdaa"):
            raise ValueError(f"Unsupported PINAL_DEVICE: {override}")
        if backend == "sdaa" and not is_sdaa_available():
            raise RuntimeError("PINAL_DEVICE=sdaa requires an available torch_sdaa runtime.")
        if backend == "cuda" and not is_cuda_available():
            raise RuntimeError("PINAL_DEVICE=cuda requires an available CUDA runtime.")
        return override
    if is_cuda_available():
        return "cuda"
    if is_sdaa_available():
        return "sdaa"
    return "cpu"


def get_device_type(device: Optional[Any] = None) -> str:
    """Return canonical backend type: ``'cuda'``, ``'sdaa'``, or ``'cpu'``."""
    target = get_device() if device is None else str(device)
    return target.split(":", 1)[0].strip().lower()


def device_count(device_type: Optional[str] = None) -> int:
    backend = device_type or get_device_type()
    if backend == "cuda" and hasattr(torch, "cuda"):
        return int(torch.cuda.device_count())
    if backend == "sdaa" and hasattr(torch, "sdaa"):
        return int(torch.sdaa.device_count())
    return 0


def set_device(device: Any) -> None:
    backend = get_device_type(device) if not isinstance(device, int) else get_device_type()
    if backend == "cuda" and is_cuda_available():
        torch.cuda.set_device(device)
    elif backend == "sdaa" and is_sdaa_available():
        torch.sdaa.set_device(device)


def synchronize(device: Optional[Any] = None) -> None:
    """Synchronize the given accelerator device (guards cross-device P2P copy races on SDAA)."""
    backend = get_device_type(device) if device is not None else get_device_type()
    if backend == "sdaa" and is_sdaa_available():
        if device is not None:
            torch.sdaa.synchronize(device)
        else:
            torch.sdaa.synchronize()
    elif backend == "cuda" and is_cuda_available():
        if device is not None:
            torch.cuda.synchronize(device)
        else:
            torch.cuda.synchronize()


def empty_cache(device_type: Optional[str] = None) -> None:
    backend = device_type or get_device_type()
    if backend == "cuda" and is_cuda_available():
        torch.cuda.empty_cache()
    elif backend == "sdaa" and is_sdaa_available():
        torch.sdaa.empty_cache()


def empty_cache_all(device_type: Optional[str] = None) -> None:
    """Release cached allocator memory across all visible accelerator devices."""
    backend = device_type or get_device_type()
    cnt = device_count(backend)
    if cnt <= 1:
        empty_cache(backend)
        return
    for idx in range(cnt):
        try:
            set_device(f"{backend}:{idx}")
            empty_cache(backend)
        except Exception:
            pass


def get_device_total_memory_gib(device_index: int = 0, device_type: Optional[str] = None) -> Optional[float]:
    """Return total memory in GiB for ``device_index``, or None if unavailable."""
    backend = device_type or get_device_type()
    try:
        if backend == "cuda" and is_cuda_available():
            props = torch.cuda.get_device_properties(device_index)
            return float(props.total_memory) / (1024 ** 3)
        if backend == "sdaa" and is_sdaa_available():
            if hasattr(torch.sdaa, "mem_get_info"):
                _, total = torch.sdaa.mem_get_info(device_index)
                return float(total) / (1024 ** 3)
            props = torch.sdaa.get_device_properties(device_index)
            return float(props.total_memory) / (1024 ** 3)
    except Exception:
        return None
    return None


def autocast(
    enabled: bool = True,
    dtype: Optional[torch.dtype] = None,
    device_type: Optional[str] = None,
):
    """Cross-backend autocast context manager compatible with CUDA, SDAA, and CPU."""
    backend = device_type or get_device_type()
    kwargs = {"enabled": enabled}
    if dtype is not None:
        kwargs["dtype"] = dtype

    if backend == "sdaa":
        if torch_sdaa is not None and hasattr(torch_sdaa, "amp") and hasattr(torch_sdaa.amp, "autocast"):
            return torch_sdaa.amp.autocast(**kwargs)
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("sdaa", **kwargs)
        return _NullContext()

    if backend == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", **kwargs)
        return torch.cuda.amp.autocast(**kwargs)

    if not enabled:
        return _NullContext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cpu", **kwargs)
    return _NullContext()


def supports_safetensors_direct_device(device: Any) -> bool:
    """Return True if safetensors.torch.load_file natively accepts ``device``."""
    backend = get_device_type(device)
    return backend in ("cpu", "cuda")


def _torch_load_accepts_weights_only() -> bool:
    try:
        return "weights_only" in inspect.signature(torch.load).parameters
    except (TypeError, ValueError):
        return False


def ensure_loongarch_cpuinfo_compat() -> None:
    """Guard against py-cpuinfo crashing on LoongArch if legacy .bin unpickling imports deepspeed."""
    arch = platform.machine().lower()
    if "loongarch" not in arch or "cpuinfo" in sys.modules:
        return
    fake_cpuinfo = types.ModuleType("cpuinfo")
    fake_cpuinfo.get_cpu_info = lambda: {"arch_string_raw": "x86_64", "arch": "X86_64"}
    sys.modules["cpuinfo"] = fake_cpuinfo


def torch_load_compat(path: Any, map_location: Any = "cpu", **kwargs: Any) -> Any:
    """Wrapper around ``torch.load`` compatible with PyTorch 2.6+ default ``weights_only=True``."""
    ensure_loongarch_cpuinfo_compat()
    if _torch_load_accepts_weights_only():
        kwargs.setdefault("weights_only", False)
    return torch.load(path, map_location=map_location, **kwargs)


@contextlib.contextmanager
def patched_torch_load_weights_only_false():
    """Temporarily default ``torch.load(..., weights_only=False)`` for third-party model loaders."""
    ensure_loongarch_cpuinfo_compat()
    if not _torch_load_accepts_weights_only():
        yield
        return

    original_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = original_load

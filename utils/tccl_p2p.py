"""Asynchronous cross-device copy for the SDAA pipeline using TCCL send/recv.

The T100 cards used here do not support direct P2P copies reliably.  PyTorch's
``tensor.to(other_device)`` path needs host-side synchronization to avoid races,
which drains the device queues at every pipeline-stage boundary.  TCCL P2P
send/recv can instead be enqueued on the devices' current streams, so the CPU
never has to wait for a stage to drain.  This module exposes a tiny
``copy_tensor(src, dst_device)`` wrapper around that path.

Initialization must happen once with the complete list of device ids that take
part in the pipeline (the TCCL communicator group is fixed at creation time).
If TCCL is unavailable or initialization was not performed, ``copy_tensor``
falls back to the previous synchronized ``.to()`` behavior.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Iterable, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

_DISABLED = False
_READY = False
_LIB = None
_COMMS = None
_DEVICES = []
_RANK = {}
_DTYPE_CODE = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.int32: 2,
    torch.int64: 6,
    torch.float32: 4,
    torch.float64: 5,
    torch.float16: 8,
    torch.bfloat16: 9,
}


def enabled() -> bool:
    """Whether the TCCL P2P path is allowed by environment/backend."""
    if _DISABLED or os.environ.get("PINAL_TCCL", "1") == "0":
        return False
    try:
        return bool(hasattr(torch, "sdaa") and torch.sdaa.is_available())
    except Exception:
        return False


def initialized() -> bool:
    return bool(_READY)


def _device_index(dev) -> int:
    if isinstance(dev, int):
        return int(dev)
    d = torch.device(dev)
    if d.type != "sdaa":
        raise ValueError(f"expected sdaa device, got {d}")
    if d.index is None:
        return int(torch.sdaa.current_device())
    return int(d.index)


def _stream_handle(dev_idx: int) -> int:
    return int(torch.sdaa.current_stream(dev_idx).sdaa_stream or 0)


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL("/opt/tecoai/lib64/libtccl.so")
    lib.tcclGetErrorString.restype = ctypes.c_char_p
    lib.tcclGetErrorString.argtypes = [ctypes.c_int]
    lib.tcclCommInitAll.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.tcclCommInitAll.restype = ctypes.c_int
    lib.tcclSend.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tcclSend.restype = ctypes.c_int
    lib.tcclRecv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tcclRecv.restype = ctypes.c_int
    _LIB = lib
    return lib


def _check(lib, rc: int, what: str) -> None:
    if rc != 0:
        try:
            msg = lib.tcclGetErrorString(rc).decode("utf-8", "replace")
        except Exception:
            msg = "unknown"
        raise RuntimeError(f"TCCL {what} failed rc={rc}: {msg}")


def init(devices: Optional[Sequence] = None) -> bool:
    """Create TCCL communicators for the given device ids.

    Safe to call multiple times; the first successful call wins.  Returns True
    when the fast P2P path is ready.
    """
    global _READY, _COMMS, _DEVICES, _RANK
    if _READY:
        return True
    if not enabled():
        return False
    if devices is None:
        devices = list(range(min(int(torch.sdaa.device_count()), 4)))
    dev_ids = []
    for d in devices:
        idx = _device_index(d)
        if idx not in dev_ids:
            dev_ids.append(idx)
    if len(dev_ids) < 2:
        return False

    lib = _load_lib()
    ndev = len(dev_ids)
    c_devs = (ctypes.c_int * ndev)(*dev_ids)
    comms = (ctypes.c_void_p * ndev)()
    for i in range(ndev):
        comms[i] = None
    rc = lib.tcclCommInitAll(comms, ndev, c_devs)
    if rc != 0:
        logger.warning("TCCL init failed rc=%s for devices=%s; falling back to .to()", rc, dev_ids)
        return False
    _COMMS = [int(comms[i]) for i in range(ndev)]
    _DEVICES = list(dev_ids)
    _RANK = {dev_id: rank for rank, dev_id in enumerate(dev_ids)}
    _READY = True
    logger.info("TCCL P2P initialized for devices %s", dev_ids)
    return True


def _legacy_copy(src: torch.Tensor, dst_dev: torch.device) -> torch.Tensor:
    if src.device == dst_dev:
        return src
    if src.device.type == "sdaa":
        torch.sdaa.synchronize(src.device)
        out = src.to(dst_dev)
        torch.sdaa.synchronize(dst_dev)
        return out
    return src.to(dst_dev)


def copy_tensor(src: torch.Tensor, dst_device, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Asynchronously copy ``src`` to ``dst_device`` on current SDAA streams.

    With TCCL ready and both endpoints on SDAA this enqueues ``tcclSend`` on
    the source device stream and ``tcclRecv`` on the destination device stream;
    no host synchronization is inserted.  The returned tensor (or ``out``) is
    safe to use on the destination stream after this call because subsequent
    ops on that stream are ordered after the recv.
    """
    dst_dev = torch.device(dst_device)
    if src.device == dst_dev:
        return src
    if not (_READY and src.device.type == "sdaa" and dst_dev.type == "sdaa"):
        return _legacy_copy(src, dst_dev)

    src_idx = _device_index(src.device)
    dst_idx = _device_index(dst_dev)
    src_rank = _RANK.get(src_idx)
    dst_rank = _RANK.get(dst_idx)
    code = _DTYPE_CODE.get(src.dtype)
    if src_rank is None or dst_rank is None or code is None:
        return _legacy_copy(src, dst_dev)

    src_c = src if src.is_contiguous() else src.contiguous()
    if out is None:
        out = torch.empty_like(src_c, device=dst_dev)
    elif out.shape != src_c.shape or out.dtype != src_c.dtype:
        raise ValueError(f"bad out buffer: {tuple(out.shape)}/{out.dtype}")
    count = int(src_c.numel())
    if count == 0:
        return out

    lib = _load_lib()
    with torch.sdaa.device(src_idx):
        stream = _stream_handle(src_idx)
        rc = lib.tcclSend(
            ctypes.c_void_p(src_c.data_ptr()),
            ctypes.c_size_t(count),
            ctypes.c_int(code),
            ctypes.c_int(dst_rank),
            ctypes.c_void_p(_COMMS[src_rank]),
            ctypes.c_void_p(stream),
        )
        _check(lib, rc, f"send {src_idx}->{dst_idx}")
    with torch.sdaa.device(dst_idx):
        stream = _stream_handle(dst_idx)
        rc = lib.tcclRecv(
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_size_t(count),
            ctypes.c_int(code),
            ctypes.c_int(src_rank),
            ctypes.c_void_p(_COMMS[dst_rank]),
            ctypes.c_void_p(stream),
        )
        _check(lib, rc, f"recv {dst_idx}<-{src_idx}")
    return out

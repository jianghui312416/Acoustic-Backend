"""Vendored mesoscale-eddy algorithm 1.5.0 public subset."""

from __future__ import annotations

import numpy as np

from .config import EddyConfig
from .detection import detect_eddies
from .tracking import track_eddies


def detect_and_track(
    sla_sequence, lon, lat, depth=None, times=None, config=None,
    return_raster=False, u_sequence=None, v_sequence=None,
):
    """Run the delivered OW-enabled detector on every frame, then track eddies."""
    cfg = config or EddyConfig()
    sequence = np.asarray(sla_sequence, dtype=float)
    if sequence.ndim != 3:
        raise ValueError("sla_sequence 必须为三维数组 (T, H, W)。")
    frame_count = sequence.shape[0]
    if times is not None and len(times) != frame_count:
        raise ValueError("times 长度与 sla_sequence 帧数不一致。")
    if (u_sequence is None) != (v_sequence is None):
        raise ValueError("u_sequence 与 v_sequence 必须同时提供。")
    if u_sequence is not None:
        u_sequence = np.asarray(u_sequence, dtype=float)
        v_sequence = np.asarray(v_sequence, dtype=float)
        if u_sequence.shape != sequence.shape or v_sequence.shape != sequence.shape:
            raise ValueError("地转流序列形状须与 SLA 序列一致。")

    frames = []
    for index in range(frame_count):
        frames.append(detect_eddies(
            sequence[index], lon, lat, depth=depth,
            time=times[index] if times is not None else index,
            config=cfg, return_raster=return_raster,
            u=u_sequence[index] if u_sequence is not None else None,
            v=v_sequence[index] if v_sequence is not None else None,
        ))
    return {
        "n_frames": frame_count,
        "detections": frames,
        "tracking": track_eddies(frames, config=cfg),
    }


__all__ = ["EddyConfig", "detect_eddies", "track_eddies", "detect_and_track"]
__version__ = "1.5.0"

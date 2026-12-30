"""FFmpeg streaming MP4 & crisp two-pass palette-optimized GIF video encoder."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def encode_mp4(
    frames: Iterable[np.ndarray],
    out_path: str | Path,
    fps: int = 30,
    crf: int = 20,
    save_keyframes_dir: Path | None = None,
    keyframe_indices: tuple[int, ...] = (30, 120, 240),
) -> Path:
    """Pipe RGB uint8 frames directly to ffmpeg libx264 MP4 (yuv420p, web/GitHub playable)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc: subprocess.Popen[bytes] | None = None
    keyset = set(keyframe_indices)

    try:
        for idx, frame in enumerate(frames):
            if proc is None:
                h, w, _ = frame.shape
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "medium",
                    "-crf",
                    str(crf),
                    "-movflags",
                    "+faststart",
                    str(out),
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

            assert proc.stdin is not None
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

            if save_keyframes_dir is not None and idx in keyset:
                save_keyframes_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(save_keyframes_dir / f"{out.stem}_f{idx:04d}.png")
    finally:
        if proc is not None and proc.stdin is not None:
            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed encoding {out} with exit code {ret}")
    return out


def mp4_to_gif(
    mp4_path: str | Path,
    gif_path: str | Path,
    fps: int = 20,
    width: int = 864,
    max_colors: int = 192,
) -> Path:
    """Convert MP4 to a crisp, lightweight GitHub-README-friendly GIF via two-pass palettegen."""
    src = Path(mp4_path)
    dst = Path(gif_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,"
        f"split[s0][s1];"
        f"[s0]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        vf,
        "-loop",
        "0",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def extract_keyframe_png(mp4_path: str | Path, png_path: str | Path, timestamp_sec: float = 3.0) -> Path:
    """Extract a single crisp PNG frame from an MP4 for visual inspection or documentation."""
    dst = Path(png_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        str(timestamp_sec),
        "-i",
        str(mp4_path),
        "-vframes",
        "1",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst

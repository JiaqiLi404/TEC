"""Decode benchmark videos and assign timestamps to pairs of sampled frames."""

from __future__ import annotations

import ctypes
import glob
import os
import time
from dataclasses import dataclass

import torch

SPATIAL_MERGE = 2
TEMPORAL_PATCH = 2
DECODE_ATTEMPTS = 4
REKV_CHUNK = 32
_FFMPEG_READY = False


def single_threaded_ffmpeg() -> list[str]:
    """Limit decoder threads so independent shards can share one machine."""
    global _FFMPEG_READY
    if _FFMPEG_READY:
        return []
    _FFMPEG_READY = True
    done = []
    try:
        import av
        for library in glob.glob(os.path.join(os.path.dirname(av.__file__) + ".libs", "libavutil*.so*")):
            ctypes.CDLL(library).av_cpu_force_count(1)
            done.append(library)
    except Exception:  # Use the decoder default when the bundled library is unavailable.
        pass
    return done


@dataclass
class VideoFrames:
    frames: torch.Tensor  # [N, C, H, W] float (0..255), already resized
    frame_indices: list[int]  # raw-frame index of every sampled frame
    fps: float  # native frame rate of the file
    total_frames: int
    backend: str

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps

    @property
    def metadata(self) -> dict:
        """The dict expected by ``Qwen3VLProcessor(video_metadata=...)``."""
        return {"fps": self.fps, "frames_indices": self.frame_indices,
                "total_num_frames": self.total_frames, "video_backend": self.backend}

    def step_times(self) -> torch.Tensor:
        """Return the processor timestamp of each patch."""
        indices = list(self.frame_indices)
        if len(indices) % TEMPORAL_PATCH:
            indices.extend(indices[-1] for _ in range(TEMPORAL_PATCH - len(indices) % TEMPORAL_PATCH))
        stamps = [index / self.fps for index in indices]
        steps = [(stamps[i] + stamps[i + TEMPORAL_PATCH - 1]) / 2 for i in range(0, len(stamps), TEMPORAL_PATCH)]
        return torch.tensor(steps, dtype=torch.float64)

    def step_ends(self) -> torch.Tensor:
        """Return the last visible frame time in each patch."""
        indices = list(self.frame_indices)
        if len(indices) % TEMPORAL_PATCH:
            indices.extend(indices[-1] for _ in range(TEMPORAL_PATCH - len(indices) % TEMPORAL_PATCH))
        return torch.tensor([max(indices[i:i + TEMPORAL_PATCH]) / self.fps for i in range(0, len(indices), TEMPORAL_PATCH)],
                            dtype=torch.float64)

    @property
    def steps(self) -> int:
        """Temporal steps the vision tower will produce (two frames each, the last one padded)."""
        return -(-len(self.frame_indices) // TEMPORAL_PATCH)


def rekv_frame_indices(num_frames: int, average_fps: float, sample_fps: float = 0.5) -> list[int]:
    """Sample equally spaced frames using ReKV's rounded source frame rate."""
    step = max(1, int(round(float(average_fps)) / float(sample_fps)))
    return list(range(0, int(num_frames), step))


def rekv_until(indices: list[int], fps: float, until: float) -> list[int]:
    """Keep only frames available when the question arrives."""
    kept = max(1, sum(1 for index in indices if index / fps <= float(until)))
    return indices[:-(-kept // TEMPORAL_PATCH) * TEMPORAL_PATCH]


def load_video_rekv(path: str, *, patch_size: int = 16, frame_tokens: int = 196, min_tokens: int = 16,
                    sample_fps: float = 0.5, until: float | None = None) -> VideoFrames:
    """Sample at ReKV's rate and resize each patch within the token cap."""
    from qwen_vl_utils.vision_process import smart_resize
    from torchcodec.decoders import VideoDecoder
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F

    decoder = VideoDecoder(path, seek_mode="exact")
    total, fps = int(decoder.metadata.num_frames), float(decoder.metadata.average_fps)
    indices = rekv_frame_indices(total, fps, sample_fps)
    if until is not None:
        indices = rekv_until(indices, fps, until)
    factor = patch_size * SPATIAL_MERGE
    parts, size = [], None
    for first in range(0, len(indices), REKV_CHUNK):
        chunk = decoder.get_frames_at(indices=indices[first:first + REKV_CHUNK]).data  # [k, C, H, W] uint8
        if size is None:
            size = smart_resize(int(chunk.shape[2]), int(chunk.shape[3]), factor=factor,
                                min_pixels=min_tokens * factor * factor, max_pixels=int(frame_tokens) * factor * factor)
        parts.append(F.resize(chunk, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True))
    return VideoFrames(frames=torch.cat(parts).float(), frame_indices=indices, fps=fps, total_frames=total,
                       backend="torchcodec")


def load_video(path: str, *, patch_size: int = 16, total_tokens: int = 16384, min_tokens: int = 16,
               decoder: str | None = None, frame_tokens: int | None = None, sample: str | None = None,
               until: float | None = None) -> VideoFrames:
    """Decode and resize a video using the selected grounding or retrieval protocol."""
    if sample is not None:
        if sample != "rekv" or (decoder and decoder != "torchcodec"):
            raise ValueError("load_video: sample is rekv (torchcodec)")
        return load_video_rekv(path, patch_size=patch_size, frame_tokens=int(frame_tokens or 196), min_tokens=min_tokens,
                               until=until)
    if until is not None:
        raise ValueError("load_video: until cuts ReKV's frames (sample='rekv')")
    if decoder:
        os.environ["FORCE_QWENVL_VIDEO_READER"] = decoder
    import qwen_vl_utils

    single_threaded_ffmpeg()
    factor = patch_size * SPATIAL_MERGE
    element = {"type": "video", "video": path, "min_pixels": min_tokens * factor * factor}
    if frame_tokens is None:
        element["total_pixels"] = total_tokens * factor * factor
    else:  # Apply the same resolution cap to every frame.
        element.update(max_pixels=int(frame_tokens) * factor * factor, total_pixels=10 ** 13)
    messages = [[{"role": "user", "content": [element]}]]
    for attempt in range(DECODE_ATTEMPTS):
        try:
            _, videos, _ = qwen_vl_utils.process_vision_info(
                messages, image_patch_size=patch_size, return_video_kwargs=True, return_video_metadata=True)
            break
        except BlockingIOError:
            if attempt == DECODE_ATTEMPTS - 1:
                raise
            time.sleep(5 * (attempt + 1))
    frames, meta = videos[0]
    backend = str(meta.get("video_backend", "unknown"))
    if decoder and backend != decoder:
        raise RuntimeError(f"{path} was decoded with {backend}, not {decoder} (qwen_vl_utils fell back; see the log)")
    return VideoFrames(frames=frames, frame_indices=[int(i) for i in meta["frames_indices"]],
                       fps=float(meta["fps"]), total_frames=int(meta["total_num_frames"]), backend=backend)

"""Video loading: a decode that hits a transient resource error is repeated instead of failing the run."""

import sys
import types

import pytest
import torch

from src.tec.video import loading


def _fake_utils(failures: int):
    calls = {"n": 0}

    def process_vision_info(messages, **kwargs):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        meta = {"frames_indices": [0, 15], "fps": 30.0, "total_num_frames": 60, "video_backend": "fake"}
        return None, [(torch.zeros(2, 3, 28, 28), meta)], {}

    return types.SimpleNamespace(process_vision_info=process_vision_info), calls


def test_transient_decode_errors_are_retried(monkeypatch):
    module, calls = _fake_utils(failures=2)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", module)
    monkeypatch.setattr(loading.time, "sleep", lambda seconds: None)
    video = loading.load_video("clip.mp4")
    assert calls["n"] == 3 and video.frame_indices == [0, 15] and video.duration == pytest.approx(2.0)


def test_the_token_cap_sets_the_pixels_qwen_vl_utils_may_sample(monkeypatch):
    seen = []
    module, _ = _fake_utils(failures=0)
    process = module.process_vision_info

    def recording(messages, **kwargs):
        seen.append(messages[0][0]["content"][0])
        return process(messages, **kwargs)

    monkeypatch.setitem(sys.modules, "qwen_vl_utils", types.SimpleNamespace(process_vision_info=recording))
    loading.load_video("clip.mp4")
    loading.load_video("clip.mp4", total_tokens=65536)
    assert [element["total_pixels"] for element in seen] == [16384 * 32 * 32, 65536 * 32 * 32]


def test_a_fixed_resolution_caps_every_frame_and_keeps_the_frame_rate(monkeypatch):
    seen = []
    module, _ = _fake_utils(failures=0)
    process = module.process_vision_info

    def recording(messages, **kwargs):
        seen.append(messages[0][0]["content"][0])
        return process(messages, **kwargs)

    monkeypatch.setitem(sys.modules, "qwen_vl_utils", types.SimpleNamespace(process_vision_info=recording))
    loading.load_video("short.mp4", frame_tokens=196)
    loading.load_video("short.mp4")
    assert seen[0]["max_pixels"] == 196 * 32 * 32 and seen[0]["total_pixels"] >= 10 ** 12
    assert seen[1]["total_pixels"] == 16384 * 32 * 32 and "max_pixels" not in seen[1]
    assert not {"fps", "max_frames", "nframes"} & (set(seen[0]) | set(seen[1]))  # qwen_vl_utils' 2 FPS and 768 frames


def test_rekv_reads_every_frame_of_its_stride_from_the_first(monkeypatch):
    assert loading.rekv_frame_indices(250, 29.97) == [0, 60, 120, 180, 240]  # round(29.97) = 30: every 60th frame
    assert loading.rekv_frame_indices(100, 25.0) == [0, 50] and loading.rekv_frame_indices(5, 0.4) == [0, 1, 2, 3, 4]
    calls = []
    monkeypatch.setattr(loading, "load_video_rekv", lambda path, **kwargs: calls.append(kwargs) or "frames")
    assert loading.load_video("v.mp4", sample="rekv", decoder="torchcodec") == "frames" and calls[0]["frame_tokens"] == 196
    for bad in ({"sample": "uniform"}, {"sample": "rekv", "decoder": "decord"}):
        with pytest.raises(ValueError):
            loading.load_video("v.mp4", **bad)


def test_rekv_frames_come_out_the_same_in_chunks(monkeypatch):
    pytest.importorskip("qwen_vl_utils")
    reads = []

    def frame(index):  # a reproducible 240 x 426 frame per index
        return torch.randint(0, 256, (3, 240, 426), generator=torch.Generator().manual_seed(index), dtype=torch.uint8)

    class Decoder:  # 300 frames at 25 fps: ReKV reads every 50th, frames 0, 50, ..., 250
        metadata = types.SimpleNamespace(num_frames=300, average_fps=25.0)

        def __init__(self, path, seek_mode):
            assert seek_mode == "exact"

        def get_frames_at(self, indices):
            reads.append(list(indices))
            return types.SimpleNamespace(data=torch.stack([frame(i) for i in indices]))

    # Isolate frame sampling and resizing from the native video decoder.
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", types.SimpleNamespace(VideoDecoder=Decoder))
    monkeypatch.setattr(loading, "REKV_CHUNK", 10 ** 6)
    whole = loading.load_video_rekv("v.mp4", frame_tokens=16, min_tokens=4)  # downscaled to 96 x 160, antialiased
    monkeypatch.setattr(loading, "REKV_CHUNK", 4)
    chunked = loading.load_video_rekv("v.mp4", frame_tokens=16, min_tokens=4)
    assert reads == [[0, 50, 100, 150, 200, 250], [0, 50, 100, 150], [200, 250]]
    assert chunked.frames.shape == (6, 3, 96, 160) and chunked.frames.dtype == torch.float32
    assert torch.equal(chunked.frames, whole.frames) and chunked.frame_indices == whole.frame_indices


def test_a_persistent_decode_error_still_fails(monkeypatch):
    module, calls = _fake_utils(failures=99)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", module)
    monkeypatch.setattr(loading.time, "sleep", lambda seconds: None)
    with pytest.raises(BlockingIOError):
        loading.load_video("clip.mp4")
    assert calls["n"] == loading.DECODE_ATTEMPTS


def test_single_threaded_ffmpeg_is_harmless_without_pyav_libraries(monkeypatch, tmp_path):
    package = tmp_path / "av"
    package.mkdir()
    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(__file__=str(package / "__init__.py")))
    monkeypatch.setattr(loading, "_FFMPEG_READY", False)
    assert loading.single_threaded_ffmpeg() == []  # no bundled libavutil next to this "av": nothing to set
    assert loading.single_threaded_ffmpeg() == [] and loading._FFMPEG_READY  # and only tried once

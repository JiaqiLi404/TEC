import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import src.tec.selection  # noqa: F401  (registers the selectors)
from src.tec.data.samples import Sample
from src.tec.eval import runner
from src.tec.eval.runner import Variant
from src.tec.models.base import Prompt, RunOutput, VisualTokens
from src.tec.selection.base import Selection, Selector
from src.tec.video.loading import VideoFrames


def make_video(frames=12):
    return VideoFrames(frames=torch.arange(frames, dtype=torch.float32).view(frames, 1, 1, 1).expand(frames, 3, 4, 4),
                       frame_indices=[15 * i for i in range(frames)], fps=30.0, total_frames=15 * frames, backend="test")


class FakeEngine:
    """Records what it is asked to build and run; 6 tokens per step."""

    def __init__(self):
        self.streams, self.runs, self.infinipot, self.hermes = [], [], [], []

    def _sync(self):
        pass

    def encode_video(self, video):
        return VisualTokens(feats=torch.randn(video.steps, 6, 8), grid=(2, 3), times=video.step_times(), duration=video.duration)

    def build_prompt(self, tokens, query):
        return Prompt(input_ids=torch.zeros(1, dtype=torch.long), video_pos=torch.zeros(1, dtype=torch.long),
                      position_ids=torch.zeros(3, 1, dtype=torch.long), next_position=1, query=query,
                      query_embeds=torch.randn(3, 8))

    def answer_ids(self, text, eos=True):
        return [1, 2]

    def stream_memory(self, tokens, prompt, keep, window=None, **options):
        self.stream_options = getattr(self, "stream_options", []) + [options]
        self.streams.append((len(keep), window))
        return {"keep": keep.clone()}

    def infinipot_memory(self, tokens, prompt, budget, on_step=None):
        """InfiniPot-V's memory: 2 layers of 3 key-value heads, each holding the budget and 4 text positions; 2-step blocks."""
        self.infinipot.append(budget)
        for step in range(1, tokens.T, 2):
            if on_step is not None:
                on_step(step, 0.02, 40 + step)
        return {"keep": torch.arange(budget).expand(2, 3, -1).clone(),
                "rows": torch.arange(budget + 4).expand(2, 3, -1).clone(), "info": {"block": 2, "compressions": 3}}

    def hermes_memory(self, tokens, prompt, budget, on_step=None):
        """HERMES's memory: every layer the same in its 3 key-value heads, the budget and 4 text positions."""
        self.hermes.append(budget)
        return {"keep": torch.arange(budget).expand(2, 3, -1).clone(),
                "rows": torch.arange(budget + 4).expand(2, 3, -1).clone(), "info": {"compressions": 5}}

    def run(self, tokens, prompt, keep, feats=None, deepstack=None, max_new_tokens=64, draft=None, memory=None):
        if memory is not None:  # a memory is read as it was built, with its own kept tokens
            assert torch.equal(memory["keep"], keep) and feats is None
        self.runs.append(memory is not None)
        return RunOutput(text="1.0 - 2.0", token_ids=[1, 2, 3], kept_tokens=int(keep.shape[-1]), prefix_len=len(keep) + 10,
                         timing={"prefill_s": 0.02, "decode_s": 0.01, "decode_passes": 2}, logprob=0.0)


def sweep(tmp_path, monkeypatch, engine, variants, queries=3, **kwargs):
    monkeypatch.setattr(runner, "load_video", lambda path, **kwargs: make_video(12))
    samples = [Sample(uid=f"c:test:{i}", dataset="c", split="test", video_id="v", video_path="v.mp4", query=f"q{i}",
                      target=(1.0, 2.0)) for i in range(queries)]
    variants = [Variant.parse(v) if isinstance(v, str) else v for v in variants]
    runner.run_sweep(engine, samples, variants, tmp_path / "records.jsonl", prefetch=1, log=lambda message: None, **kwargs)
    return [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]


def test_variant_names_parse():
    method = "coverfold"
    v = Variant.parse(f"kv:window=2+{method}@0.125")
    assert v.kv_stream and v.kv_window == 2 and v.ratio == 0.125 and v.selector.spec == method
    assert Variant.parse("kv:window=none+dtd@0.125").kv_window is None and Variant.parse("kv:window=0+dtd@0.125").kv_window == 0
    assert not Variant.parse("dtd@0.25").kv_stream and Variant.parse("full").ratio == 1.0
    for bad in ("kv+dtd@0.5", "kv:window=2+kv:window=2+dtd@0.5", "skip:keep=0.5+dtd@0.5", "kv:late=12+dtd@0.5",
                "kv:window=-1+dtd@0.5", "kv:window=2,text=digits+dtd@0.5", "kv:drop=end+dtd@0.5",
                "kv:fold=1+dtd@0.5", "kv:window+dtd@0.5", "kv:+dtd@0.5"):
        with pytest.raises(ValueError):
            Variant.parse(bad)


def test_every_preset_variant_parses():
    presets = sorted((Path(__file__).resolve().parents[2] / "configs" / "tec" / "exp").glob("*.txt"))
    names = [line.split("#", 1)[0].strip() for path in presets for line in path.read_text(encoding="utf-8").splitlines()]
    assert presets and all(Variant.parse(name) for name in names if name)


def test_pruned_variants_record_every_answer_and_resume(tmp_path, monkeypatch):
    engine = FakeEngine()
    records = sweep(tmp_path, monkeypatch, engine, ["full", "dtd@0.5", "stcpruner@0.25"])
    assert len(records) == 9 and not any(engine.runs)
    by = {(r["uid"], r["variant"]): r for r in records}
    assert by[("c:test:0", "full")]["kept"] == 36 and "token_ids" in by[("c:test:0", "full")]
    assert by[("c:test:0", "dtd@0.5")]["kept"] == 18 and by[("c:test:0", "stcpruner@0.25")]["kept"] == 9
    assert by[("c:test:1", "dtd@0.5")]["iou"] == pytest.approx(1.0)
    assert len(sweep(tmp_path, monkeypatch, FakeEngine(), ["full", "dtd@0.5", "stcpruner@0.25"])) == 9  # nothing is redone


def test_a_stream_is_built_once_per_video_and_again_when_the_selection_changes(tmp_path, monkeypatch):
    engine = FakeEngine()
    records = sweep(tmp_path, monkeypatch, engine, ["kv:window=1+dtd@0.5"])
    assert engine.streams == [(18, 1)] and len(records) == 3 and all(engine.runs)

    class Asks(Selector):  # keeps a different token for every question
        def select(self, ctx, budget):
            return Selection(torch.tensor([int(ctx.prompt.query[1:])]))

    other = tmp_path / "other"
    other.mkdir()
    engine = FakeEngine()
    sweep(other, monkeypatch, engine, [Variant(name="kv:window=0+asks@0.5", selector=Asks(), ratio=0.5, kv_stream=True,
                                               kv_window=0)])
    assert engine.streams == [(1, 0)] * 3


def test_infinipot_has_no_selector_and_streams_once_per_video(tmp_path, monkeypatch):
    variant = Variant.parse("infinipot@0.125")
    assert variant.infinipot == "stream" and variant.selector is None and not variant.kv_stream and not variant.oracle
    assert variant.ratio == 0.125 and not Variant.parse("dtd@0.125").infinipot
    assert Variant.parse("infinipot_rekv@0.25").infinipot == "rekv"
    for bad in ("kv:window=2+infinipot@0.125", "kv:window=4,comp=0:18+infinipot@0.125", "kv:window=2+infinipot_rekv@0.1"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    engine = FakeEngine()
    records = sweep(tmp_path, monkeypatch, engine, ["infinipot@0.5"])
    assert engine.infinipot == [18] and engine.runs == [True] * 3  # one stream for the video's three questions
    assert all(r["kept"] == 18 and r["info"] == {"block": 2, "compressions": 3} for r in records)
    with pytest.raises(ValueError, match="infinipot_rekv"):
        sweep(tmp_path, monkeypatch, engine, ["infinipot_rekv@0.5"])


def test_hermes_has_no_selector_and_streams_once_per_video(tmp_path, monkeypatch):
    engine = FakeEngine()
    records = sweep(tmp_path, monkeypatch, engine, ["hermes@0.5"])
    assert engine.hermes == [18] and engine.infinipot == [] and engine.runs == [True] * 3  # one stream, three questions
    assert all(r["kept"] == 18 and r["info"] == {"compressions": 5} for r in records)
    with pytest.raises(ValueError, match="hermes_rekv"):
        sweep(tmp_path, monkeypatch, engine, ["hermes_rekv@0.5"])
    with pytest.raises(ValueError):  # no per-step quotas: HERMES cuts its own cache
        sweep(tmp_path, monkeypatch, engine, ["hermes@0.5"], count_text=True, quota="step")
    from src.tec.eval.latency import bench_kind

    assert bench_kind(Variant.parse("hermes@0.5")) == "hermes"  # timed as its own stream, like InfiniPot-V


def test_tile_tokens_repeats_the_video_with_continuing_timestamps():
    from src.tec.eval.latency import tile_tokens

    tokens = VisualTokens(feats=torch.randn(3, 4, 2), grid=(2, 2), times=torch.tensor([0.5, 1.5, 2.5], dtype=torch.float64),
                          duration=3.0, deepstack=[torch.randn(12, 2)], saliency=torch.rand(3, 4))
    long = tile_tokens(tokens, 7)
    assert long.T == 7 and torch.equal(long.feats[3], tokens.feats[0]) and torch.equal(long.feats[6], tokens.feats[0])
    assert torch.allclose(long.times, 0.5 + torch.arange(7, dtype=torch.float64)) and long.duration == 7.0
    assert long.deepstack[0].shape == (28, 2) and torch.equal(long.deepstack[0][12:16], tokens.deepstack[0][:4])
    assert long.saliency.shape == (7, 4) and torch.equal(long.saliency[4], tokens.saliency[1])  # StreamingTOM / VisionZip


def test_a_streamed_video_reads_the_same_rows_as_the_tiled_one_and_kept_tokens_repeat_step_by_step():
    from src.tec.eval.latency import streamed, tile_keep, tile_tokens

    tokens = VisualTokens(feats=torch.randn(3, 4, 2), grid=(2, 2), times=torch.arange(3.0), duration=3.0,
                          deepstack=[torch.randn(12, 2), torch.randn(12, 2)], saliency=torch.rand(3, 4))
    tiled, long = tile_tokens(tokens, 7), streamed(tokens, 7)
    assert torch.equal(long.feats, tiled.feats) and long.saliency is None and torch.equal(long.times, tiled.times)
    rows = torch.tensor([0, 5, 13, 27])
    assert all(torch.equal(p[rows], t[rows]) for p, t in zip(long.deepstack, tiled.deepstack))
    keep = torch.tensor([9, 1, 6])  # over 3 steps of 4 tokens; sorted, then again every 3 steps
    assert tile_keep(keep, 3, 7, 4).tolist() == [1, 6, 9, 13, 18, 21, 25]
    assert tile_keep(keep, 3, 2, 4).tolist() == [1, 6]


def test_time_stream_asks_for_the_three_streams():
    from src.tec.eval.latency import time_stream

    class Streams:
        def __init__(self):
            self.calls = []

        def stream_memory(self, tokens, prompt, keep, window=None, feed="all", on_step=None, comp=None):
            self.calls.append((len(keep), window, feed) + ((comp,) if comp else ()))
            for step in range(tokens.T):
                on_step(step, 0.01, 10 * (step + 1))
            return {}

    engine = Streams()
    tokens = VisualTokens(feats=torch.randn(3, 4, 2), grid=(2, 2), times=torch.arange(3.0), duration=3.0)
    keep = torch.tensor([0, 5, 9])
    results = [time_stream(engine, tokens, None, keep, mode) for mode in ("full", "evict", "pruned", "comp")]
    assert time_stream(engine, tokens, None, keep, "evict", window=4)["window"] == 4 and results[1]["window"] == 2
    assert engine.calls == [(12, None, "all"), (3, 2, "all"), (3, None, "kept"), (3, 2, "all", (12, 18)), (3, 4, "all")]
    assert results[3]["comp"] == [12, 18] and results[3]["window"] == 2
    assert results[1]["positions"] == [10, 20, 30] and len(results[2]["seconds"]) == 3
    with pytest.raises(ValueError):
        time_stream(engine, tokens, None, keep, "half")


def test_time_stream_takes_qwen35s_state_and_the_readers_and_spreads_an_infinipot_block_over_its_steps():
    from src.tec.eval.latency import time_stream

    class Streams:
        def __init__(self):
            self.calls = []

        def stream_memory(self, tokens, prompt, keep, window=None, feed="all", on_step=None, comp=None, state="aux",
                          readers="text"):
            self.calls.append(("stream", window, comp, state, readers))
            return {}

        def infinipot_memory(self, tokens, prompt, budget, on_step=None):
            self.calls.append(("infinipot", budget))
            on_step(1, 0.4, 7)  # a block of steps 0-1
            on_step(4, 0.3, 9)  # a block of steps 2-4
            return {"keep": torch.zeros(2, 2, budget, dtype=torch.long)}

    engine = Streams()
    tokens = VisualTokens(feats=torch.randn(5, 4, 2), grid=(2, 2), times=torch.arange(5.0), duration=5.0)
    keep = torch.tensor([0, 5, 9])
    time_stream(engine, tokens, None, keep, "comp", window=4, comp=(0, 32), state="main", readers="all")
    time_stream(engine, tokens, None, keep, "comp", window=4, comp=(0, 16))
    time_stream(engine, tokens, None, keep, "pruned", readers="all")  # only the compensation has readers
    result = time_stream(engine, tokens, None, keep, "infinipot", keep_memory=True)
    assert engine.calls == [("stream", 4, (0, 32), "main", "all"), ("stream", 4, (0, 16), "aux", "text"),
                            ("stream", None, None, "aux", "text"), ("infinipot", 3)]
    assert result["seconds"] == pytest.approx([0.2, 0.2, 0.1, 0.1, 0.1]) and result["positions"] == [7, 7, 9, 9, 9]
    assert result["blocks"] == [(1, 2, pytest.approx(0.4)), (4, 3, pytest.approx(0.3))]  # last step, steps, seconds
    assert result["every"].shape == (2, 2, 3) and result["comp"] is None and result["window"] is None
    assert "end_allocated_gb" in result  # the memory held as the last step (block) ended


def test_time_stream_times_hermes_step_by_step():
    from src.tec.eval.latency import time_stream

    class Hermes:
        def hermes_memory(self, tokens, prompt, budget, on_step=None):
            self.budget = budget
            for step, (seconds, positions) in enumerate([(0.1, 6), (0.2, 9), (0.3, 9)]):
                on_step(step, seconds, positions)  # after every step, its cut included
            return {"keep": torch.zeros(4, 2, budget, dtype=torch.long)}

    engine = Hermes()
    tokens = VisualTokens(feats=torch.randn(3, 4, 2), grid=(2, 2), times=torch.arange(3.0), duration=3.0)
    result = time_stream(engine, tokens, None, torch.tensor([0, 5, 9]), "hermes", keep_memory=True)
    assert engine.budget == 3 and result["seconds"] == pytest.approx([0.1, 0.2, 0.3]) and result["positions"] == [6, 9, 9]
    assert result["every"].shape == (4, 2, 3) and "blocks" not in result and result["mode"] == "hermes"
    for bad in ({"triton": True, "kv_quant": 8}, {"profile_from": 1}):
        with pytest.raises(ValueError):
            time_stream(engine, tokens, None, torch.tensor([0, 5, 9]), "hermes", **bad)


def test_the_stream_options_reach_the_engine(tmp_path, monkeypatch):
    method = "coverfold:gamma=0"
    plain = Variant.parse(f"kv:window=2+{method}@0.125")
    assert plain.kv_comp is None and plain.kv_readers == "text" and not plain.kv_fold
    ours = Variant.parse(f"kv:window=4,fold=1,comp=0:18+{method}@0.125")  # the method
    assert ours.kv_comp == (0, 18) and ours.kv_window == 4 and ours.kv_fold and ours.kv_readers == "text"
    assert Variant.parse(f"kv:window=2,fold=1,comp=12:24,readers=stamps+{method}@0.125").kv_readers == "stamps"
    for bad in ("kv:window=2,block=text+dtd@0.5", "kv:comp=0:1+dtd@0.5",
                "kv:window=2,comp=5:5+dtd@0.5", "kv:window=2,comp=x+dtd@0.5",
                "kv:window=2,readers=stamps+dtd@0.5", "kv:window=2,comp=0:1,readers=kept+dtd@0.5",
                "kv:window=2,feed=kept,comp=0:1+dtd@0.5", "kv:window=2,cap=0.5+dtd@0.5", "kv:window=2,state=main+dtd@0.5",
                "kv:window=2,comp=0:1,state=both+dtd@0.5"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    engine = FakeEngine()
    assert Variant.parse(f"kv:window=4,fold=1,comp=0:16,state=main+{method}@0.125").kv_state == "main"
    sweep(tmp_path, monkeypatch, engine, ["kv:window=2+dtd@0.25",
                                          "kv:window=2,comp=12:24+dtd@0.25",
                                          "kv:window=2,comp=12:24,readers=markers+dtd@0.25",
                                          "kv:window=2,comp=0:16,state=main+dtd@0.25"], queries=1)
    assert engine.stream_options == [{}, {"comp": (12, 24)}, {"comp": (12, 24), "readers": "markers"},
                                     {"comp": (0, 16), "state": "main"}]


def test_a_folded_stream_feeds_the_merged_kept_tokens(tmp_path, monkeypatch):
    seen = []

    class Folds(FakeEngine):
        def stream_memory(self, tokens, prompt, keep, window=None, **options):
            seen.append(tokens.feats.reshape(tokens.N, -1)[keep].clone())
            return super().stream_memory(tokens, prompt, keep, window, **options)

    method = "coverfold:gamma=0"
    assert Variant.parse(f"kv:window=2,fold=1+{method}@0.5").kv_fold and not Variant.parse(f"kv:window=2+{method}@0.5").kv_fold
    sweep(tmp_path, monkeypatch, Folds(), [f"kv:window=2,fold=1+{method}@0.5", f"kv:window=2+{method}@0.5"], queries=1)
    merged, plain = seen
    assert merged.shape == plain.shape and not torch.allclose(merged, plain)
    for bad in (f"kv:fold=1+{method}@0.5", f"kv:window=2,fold=2+{method}@0.5", f"kv:window=2,fold=1,readers=all+{method}@0.5"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="merges"):
        sweep(other, monkeypatch, Folds(), ["kv:window=2,fold=1+dtd@0.5"], queries=1)


FAKE_LM = SimpleNamespace(config=SimpleNamespace(num_key_value_heads=2, head_dim=4, num_attention_heads=4, hidden_size=16),
                          layers=[None] * 3, parameters=lambda: iter([torch.zeros(1, dtype=torch.bfloat16)]))


def test_latency_resolves_the_evaluation_preset_and_preserves_custom_variants():
    from src.tec.config.benchmarks import Benchmark
    from tools.tec.bench_stream import parse_args

    args = parse_args("--benchmark activitynet --model-size 9b --methods full coverfold+tec --ratios .125 --name demo".split())
    preset = Benchmark("activitynet", "9b")
    assert (args.subset, args.model, args.prompt, args.decoder) == (
        "activitynet/test_v600", preset.checkpoint, preset.prompt, preset.decoder)
    assert args.variants == [v.spec for v in preset.variants(["full", "coverfold+tec"], [0.125])]
    raw = parse_args("--subset custom/test --variants full dtd@0.25 --name demo".split())
    assert (raw.model, raw.decoder, raw.variants, raw.lengths) == ("Qwen3-VL-4B-Thinking", None, ["full", "dtd@0.25"], [10, 60])
    for unsupported in ("--benchmark videomme", "--benchmark charades_sta --methods tome",
                        "--benchmark activitynet --variants full", "--subset custom/test --methods coverfold"):
        with pytest.raises(SystemExit):
            parse_args(["--name", "demo", *unsupported.split()])


def test_named_latency_times_the_folded_representatives_and_benchmark_readers(tmp_path):
    from tools.tec.bench_stream import by_variant, parse_args

    seen = []
    class TimingEngine(FakeEngine):
        lm = FAKE_LM

        def build_prompt(self, tokens, query):
            prompt = super().build_prompt(tokens, query)
            prompt.step_of_pos = torch.tensor([0])
            return prompt

        def stream_memory(self, tokens, prompt, keep, window=None, on_step=None, **options):
            if tokens.T == 3:
                seen.append((keep, tokens.feats.flatten(0, 1)[keep], tokens.deepstack[0][keep], window, options))
            for step in range(tokens.T):
                on_step(step, 0.001, len(keep))
            return {"keep": keep}

    feats = torch.arange(1, 73, dtype=torch.float32).reshape(3, 6, 4)
    base = VisualTokens(feats, (2, 3), torch.tensor([0., 30., 60.]), 90., deepstack=[feats.flatten(0, 1) * 2])
    methods = ["full", "coverfold", "coverfold+tec", "dtd", "dtd+tec", "novacov", "novacov+tec"]
    args = parse_args(["--benchmark", "activitynet", "--methods", *methods, "--ratios", ".5", "--lengths", "1.5", "--name", "demo"])
    by_variant(TimingEngine(), base, SimpleNamespace(query="when"), args, tmp_path, 1.0)
    full, plain, tec, dtd, dtd_tec, novacov, novacov_tec = seen[1::2]
    assert torch.equal(full[1], feats.flatten(0, 1))
    assert not torch.equal(plain[1], full[1][plain[0]]) and torch.equal(plain[1], tec[1])
    assert torch.equal(plain[2], 2 * plain[1]) and torch.equal(plain[2], tec[2])
    assert plain[3:] == (None, {"feed": "kept"})
    assert tec[3:] == (2, {"comp": (12, 18), "readers": "all"})
    for standalone, with_tec in ((dtd, dtd_tec), (novacov, novacov_tec)):
        assert torch.equal(standalone[1], full[1][standalone[0]]) and torch.equal(standalone[1], with_tec[1])
        assert standalone[3:] == (None, {"feed": "kept"}) and with_tec[3:] == (2, {"comp": (12, 18)})
    rows = [json.loads(line) for line in (tmp_path / "variants.jsonl").read_text().splitlines()]
    assert [r["variant"] for r in rows] == ["full"] + [f"{method}@0.5" for method in methods[1:]]
    assert all("total_ms" in r and "ttft_s" not in r for r in rows)


def test_latency_protects_named_results_and_preserves_custom_reruns(tmp_path):
    from tools.tec.bench_stream import parse_args, reserve_run

    named = parse_args("--benchmark charades_sta --name demo".split())
    assert list(named.method_names.values()) == ["coverfold+tec@0.125"]
    custom = parse_args("--subset charades_sta/test --variants full --name demo".split())
    reserve_run(tmp_path, named)
    config = (tmp_path / "manifest.json").read_text()
    for args in (named, custom):
        with pytest.raises(FileExistsError, match="different --name"):
            reserve_run(tmp_path, args)
    assert (tmp_path / "manifest.json").read_text() == config
    other = tmp_path / "custom"
    other.mkdir()
    reserve_run(other, custom)
    reserve_run(other, custom)
    with pytest.raises(FileExistsError):
        reserve_run(other, named)


def test_the_control_options_parse_and_swap_moves_the_pruned_tokens_half_the_video():
    from src.tec.eval.runner import swapped

    ours = "coverfold"
    v = Variant.parse(f"kv:window=4,fold=1,comp=0:18,delay=2,flush=1+{ours}@0.125")
    assert v.kv_flush and v.kv_delay == 2 and not v.kv_swap and v.kv_blind is None
    assert Variant.parse(f"kv:window=4,fold=1,comp=0:18,swap=1+{ours}@0.125").kv_swap
    assert Variant.parse("kv:window=none,blind=0:18+full").kv_blind == (0, 18)
    assert Variant.parse(f"kv:window=4,comp=0:18,readers=visual+{ours}@0.125").kv_readers == "visual"
    for bad in (f"kv:window=4,comp=0:18,flush=1+{ours}@0.125", f"kv:window=4,swap=1+{ours}@0.125",
                f"kv:window=4,comp=0:18,blind=0:18+{ours}@0.125", "kv:window=none,blind=3:3+full"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    tokens = VisualTokens(feats=torch.arange(4 * 2 * 1, dtype=torch.float32).view(4, 2, 1), grid=(1, 2),
                          times=torch.arange(4.0), duration=4.0)
    keep = torch.tensor([0, 3, 5, 6])  # step 0 keeps 0, step 1 keeps 1 (3), step 2 keeps 0 (5... index 4 is its 0) etc.
    out = swapped(tokens, keep).feats.reshape(-1)
    # a pruned token takes the token at the same place two steps on (T = 4, half = 2); a kept one stays
    expect = torch.tensor([0., 5., 6., 3., 0., 5., 6., 3.])
    expect[[0, 3, 5, 6]] = torch.tensor([0., 3., 5., 6.])
    assert torch.equal(out, expect)


def test_feed_q8_and_textkv_parse_and_transplant_only_the_text_keys_and_values():
    from types import SimpleNamespace

    from src.tec.eval.runner import quantize_kv, with_text_kv

    ours = "coverfold"
    assert Variant.parse(f"kv:window=none,feed=kept,q8=1+{ours}@0.25").kv_feed == "kept"
    assert Variant.parse(f"kv:window=4,fold=1,comp=0:18,textkv=into_prune+{ours}@0.125").kv_textkv == "into_prune"
    assert Variant.parse(f"kv:window=none,fold=1,feed=kept,textkv=full+{ours}@0.125").kv_textkv == "full"
    for bad in (f"kv:window=4,feed=kept,comp=0:18+{ours}@0.125", f"kv:window=4,textkv=prune+{ours}@0.125",
                f"kv:window=none,feed=kept,textkv=prune+{ours}@0.125", f"kv:window=4,comp=0:18,textkv=full+{ours}@0.125",
                f"kv:window=none,feed=some+{ours}@0.125", f"kv:window=none,feed=kept,q8=2+{ours}@0.125"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    prompt = SimpleNamespace(input_ids=torch.zeros(6, dtype=torch.long), video_pos=torch.tensor([2, 3, 4]))
    def memory(rows, fill):
        layer = SimpleNamespace(keys=torch.full((1, 2, len(rows), 4), fill), values=torch.full((1, 2, len(rows), 4), -fill))
        return {"cache": SimpleNamespace(layers=[layer]), "rows": torch.tensor(rows), "keep": torch.tensor([1])}
    target, donor = memory([0, 1, 3, 5], 1.0), memory([0, 1, 2, 3, 4, 5], 2.0)
    out = with_text_kv(target, donor, prompt)
    assert out["cache"].layers[0].keys[0, 0, :, 0].tolist() == [2.0, 2.0, 1.0, 2.0]  # the visual row kept its own
    assert out["cache"].layers[0].values[0, 0, :, 0].tolist() == [-2.0, -2.0, -1.0, -2.0]
    assert target["cache"].layers[0].keys.eq(1.0).all()  # the target itself untouched
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=torch.randn(1, 2, 5, 16), values=torch.randn(1, 2, 5, 16))])
    before = cache.layers[0].keys.clone()
    quantize_kv(cache)
    error = (cache.layers[0].keys - before).abs().max() / before.abs().max()
    assert 0 < error < 0.01


def test_counted_flops_splits_attention_from_the_linear_layers_also_with_grouped_query_attention():
    import torch.nn.functional as F

    from src.tec.eval.latency import counted_flops

    q, k, v = torch.randn(1, 32, 5, 16), torch.randn(1, 8, 40, 16), torch.randn(1, 8, 40, 16)  # 32 query heads, 8 kv heads
    expect = 2 * 32 * 5 * 40 * (16 + 16) / 1e12
    _, grouped = counted_flops(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True))  # torch's own count refuses
    _, masked = counted_flops(lambda: F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1),
                                                                     attn_mask=torch.zeros(5, 40)))
    assert grouped == pytest.approx({"total": expect, "attention": expect}) and masked == pytest.approx(grouped)
    out, linear = counted_flops(lambda: torch.nn.Linear(16, 24, bias=False)(torch.randn(1, 7, 16)))
    assert out.shape == (1, 7, 24) and linear == pytest.approx({"total": 2 * 7 * 16 * 24 / 1e12, "attention": 0.0})


def test_gpu_time_by_kind_counts_the_ops_and_our_triton_kernels_but_not_the_ops_kernels_again():
    from src.tec.eval.latency import gpu_by_kind

    events = [("aten::mm", 4000), ("aten::_scaled_dot_product_efficient_attention", 3000), ("aten::cat", 2000),
              ("aten::index", 500), ("aten::add", 100), ("void at::native::elementwise_kernel<128>", 999),
              ("partial", 1500), ("combine", 250), ("quantize_into", 50), ("matmul", 700), ("aten::empty", 0)]
    prof = SimpleNamespace(key_averages=lambda: [SimpleNamespace(key=k, self_device_time_total=us) for k, us in events])
    assert gpu_by_kind(prof) == pytest.approx({"linear": 4.7, "attention": 4.75, "cache": 2.55, "other": 0.1})


def test_rekv_protocol_encodes_once_per_video_and_variant_and_parses_as_rekv(tmp_path, monkeypatch):
    class Rekv(FakeEngine):
        def __init__(self):
            super().__init__()
            self.encoded, self.asked = [], []

        def rekv_prompt(self, tokens, question, options):
            assert len(options) == 4
            return self.build_prompt(tokens, question)

        def rekv_memory(self, tokens, prompt, keep, **options):
            self.encoded.append(len(keep))
            self.options = getattr(self, "options", []) + [options]
            return {"keep": keep.clone()}

        def infinipot_rekv_memory(self, tokens, prompt, budget):
            self.infinipot.append(budget)
            return {"keep": torch.arange(budget).expand(2, 3, -1).clone(), "info": {"quota_min": 1, "quota_max": 2}}

        def hermes_rekv_memory(self, tokens, prompt, budget):
            self.hermes.append(budget)
            return {"keep": torch.arange(budget).expand(2, 3, -1).clone(), "info": {"quota_min": 1, "quota_max": 2}}

        def rekv_answer(self, memory, prompt):
            self.asked.append(prompt.query)
            return RunOutput(text="C) a book", token_ids=[1, 2], kept_tokens=int(memory["keep"].shape[-1]), prefix_len=12,
                             timing={"prefill_s": 0.01, "decode_s": 0.01}, logprob=0.0)

    monkeypatch.setattr(runner, "load_video", lambda path, **kwargs: make_video(12))
    engine = Rekv()
    samples = [Sample(uid=f"v:test:{i}", dataset="videomme", split="test", video_id="v", video_path="v.mp4", query=f"q{i}?",
                      task="qa", extra={"options": ["a", "b", "c", "d"], "answer": i}) for i in range(3)]
    variants = [Variant.parse(n) for n in ("full", "dtd@0.5")]
    runner.run_sweep(engine, samples, variants, tmp_path / "records.jsonl", prefetch=1, log=lambda message: None, protocol="rekv")
    records = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert engine.encoded == [36, 18] and engine.asked == ["q0?", "q1?", "q2?"] * 2  # one encoding per video and variant
    assert all(r["choice"] == 2 and r["protocol"] == "rekv" for r in records) and sum(r["iou"] for r in records) == 2.0
    assert sum("encode_s" in r for r in records) == 2 and engine.options == [{}, {}]
    runner.run_sweep(engine, samples, [Variant.parse("kv:window=2,comp=12:18,readers=stamps+dtd@0.5")],
                     tmp_path / "comp.jsonl", prefetch=1, log=lambda message: None, protocol="rekv")
    assert engine.options[-1] == {"comp": (12, 18), "readers": "stamps", "reach": 2}  # the compensation reaches ReKV
    engine.asked = []
    runner.run_sweep(engine, samples, [Variant.parse("infinipot_rekv@0.5")], tmp_path / "pot.jsonl", prefetch=1,
                     log=lambda message: None, protocol="rekv")
    pots = [json.loads(line) for line in (tmp_path / "pot.jsonl").read_text().splitlines()]
    assert engine.infinipot == [18] and engine.encoded == [36, 18, 18] and engine.asked == ["q0?", "q1?", "q2?"]
    assert sum("encode_s" in r for r in pots) == 1 and all(r["kept"] == 18 and r["info"]["quota_max"] == 2 for r in pots)
    engine.asked = []
    runner.run_sweep(engine, samples, [Variant.parse("hermes_rekv@0.5")], tmp_path / "hermes.jsonl", prefetch=1,
                     log=lambda message: None, protocol="rekv")
    mems = [json.loads(line) for line in (tmp_path / "hermes.jsonl").read_text().splitlines()]
    assert engine.hermes == [18] and engine.encoded == [36, 18, 18] and engine.asked == ["q0?", "q1?", "q2?"]
    assert sum("encode_s" in r for r in mems) == 1 and all(r["kept"] == 18 for r in mems)
    for bad in (["kv:window=2+dtd@0.5"], ["kv:window=2,comp=0:1,swap=1+dtd@0.5"],
                ["kv:window=2,comp=0:1,textkv=prune+dtd@0.5"], ["kv:window=2,comp=0:1,q8=1+dtd@0.5"],
                ["infinipot@0.5"], ["hermes@0.5"]):
        with pytest.raises(ValueError):
            runner.run_sweep(engine, samples, [Variant.parse(n) for n in bad], tmp_path / "other.jsonl", prefetch=1,
                             log=lambda message: None, protocol="rekv")
    with pytest.raises(ValueError, match="under protocol=rekv"):
        runner.run_sweep(engine, samples, variants, tmp_path / "other.jsonl", prefetch=1, log=lambda message: None)
    asks = Variant.parse("dtd@0.5")  # a selector that reads the question: the video encoded once per question
    asks.selector.reads_question = True
    engine.encoded, engine.asked = [], []
    (tmp_path / "asks").mkdir()  # Keep query-dependent predictions separate.
    runner.run_sweep(engine, samples, [asks], tmp_path / "asks" / "records.jsonl", prefetch=1, log=lambda message: None,
                     protocol="rekv")
    assert engine.encoded == [18, 18, 18] and engine.asked == ["q0?", "q1?", "q2?"]
    assert sum("encode_s" in json.loads(line) for line in (tmp_path / "asks" / "records.jsonl").read_text().splitlines()) == 3


def test_a_stream_without_fold_keeps_the_same_tokens_without_merging():
    from _helpers import make_ctx

    unmerged = Variant.parse("kv:window=4,comp=0:18+coverfold:gamma=0@0.125")
    folded_ = Variant.parse("kv:window=4,fold=1,comp=0:18+coverfold:gamma=0@0.125")
    plain = Variant.parse("coverfold:gamma=0@0.125")
    assert not unmerged.selector.fold and folded_.selector.fold and plain.selector.fold
    ctx = make_ctx(t=6, rows=4, cols=5, d=16, correlated=True)
    a, b = unmerged.selector.select(ctx, 30), plain.selector.select(ctx, 30)
    assert torch.equal(a.keep, b.keep) and a.feats is None and b.feats is not None


def test_a_budget_of_k_visual_tokens_a_step_keeps_exactly_k_every_step():
    from _helpers import make_ctx
    import dataclasses

    from src.tec.eval.runner import variant_budget

    ctx = make_ctx(t=6, rows=4, cols=5, d=16, correlated=True)
    ctx = dataclasses.replace(ctx, tokens=dataclasses.replace(ctx.tokens, saliency=torch.rand(ctx.tokens.T, ctx.tokens.P)))
    for name in ("novacov@1t", "visionzip@1t", "coverfold@1t",
                 "kv:window=4,comp=0:18+novacov@2t", "coverfold:gamma=0,fold=0@1t"):
        variant = Variant.parse(name)
        k = variant.per_step
        budget = variant_budget(variant, ctx.tokens, ctx.prompt, count_text=True)
        assert budget == k * ctx.tokens.T and variant.ratio == 0.0
        keep = variant.selector.select(ctx, budget).keep
        assert torch.bincount(keep // ctx.tokens.P, minlength=ctx.tokens.T).tolist() == [k] * ctx.tokens.T, name
    for bad in ("dtd@0t", "dtd@xt", "dtd@1.5t"):
        with pytest.raises(ValueError):
            Variant.parse(bad)


def test_the_timestamp_text_counts_toward_the_budget():
    from src.tec.eval.runner import kept_budget, video_text_tokens

    assert kept_budget(100, 20, 0.25) == 10 and kept_budget(100, 20, 1.0) == 100 and kept_budget(100, 20, 0.01) == 1
    owner = torch.tensor([-1, -1, 0, 0, 0, 0, 1, 1, 1, -1])  # template, two steps of stamp + marker + visual, question
    prompt = Prompt(input_ids=torch.zeros(10, dtype=torch.long), video_pos=torch.tensor([4, 8]),
                    position_ids=torch.zeros(3, 10, dtype=torch.long), next_position=10, query="q",
                    query_embeds=torch.zeros(1, 8), step_of_pos=owner)
    assert video_text_tokens(prompt) == 5
    with pytest.raises(ValueError):
        kept_budget(100, 20, 0.0)

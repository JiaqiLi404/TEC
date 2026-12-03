import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src.tec.config.benchmarks import Benchmark
from src.tec.config.env import Env, load_env
from src.tec.eval.variants import Variant
from tools.tec import run_sweep


@pytest.mark.parametrize(("dataset", "size", "layers", "reach", "readers", "state"), [
    ("charades_sta", "4b", (0, 18), 4, ("all", "all"), "aux"),
    ("activitynet", "8b", (12, 18), 2, ("text", "text"), "aux"),
    ("activitynet", "9b", (0, 32), 4, ("text", "all"), "main"),
    ("videomme", "9b", (0, 32), 4, ("all", "all"), "main"),
    ("longvideobench", "9b", (0, 16), 4, ("stamps", "stamps"), "aux"),
])
def test_published_tec_settings(dataset, size, layers, reach, readers, state):
    variants = Benchmark(dataset, size).variants(["coverfold+tec"], [0.125, 0.25])
    assert tuple(v.kv_readers for v in variants) == readers
    for v in variants:
        assert (v.kv_comp, v.kv_window, v.kv_state) == (layers, reach, state)
        assert v.kv_fold and v.selector.fold and v.spec.startswith("kv:")
        assert v.name == f"coverfold+tec@{v.ratio:g}"


def test_qa_baselines_use_the_recorded_readers_and_cache_protocols():
    specs = set(Benchmark("longvideobench", "4b").baseline_specs([0.125]))
    assert {"kv:window=4,fold=1,comp=0:18,readers=stamps+tome@0.125",
            "kv:window=4,comp=0:18+novacov@0.125", "flashvid@0.125",
            "infinipot_rekv@0.125", "hermes_rekv@0.125"} <= specs
    assert "infinipot@0.125" not in specs


@pytest.mark.parametrize(("dataset", "size", "method", "spec"), [
    ("charades_sta", "4b", "hermes", "hermes@0.125"),
    ("videomme", "4b", "infinipot", "infinipot_rekv@0.125"),
    ("longvideobench", "4b", "hermes", "hermes_rekv@0.125"),
    ("charades_sta", "4b", "holitom", "holitom:tau=0.65@0.125"),
    ("longvideobench", "8b", "visionzip+tec", "kv:window=4,fold=1,comp=0:18+visionzip@0.125"),
    ("longvideobench", "9b", "tome+tec", "kv:window=4,fold=1,comp=0:16,readers=stamps+tome@0.125"),
])
def test_named_baselines_use_matching_group_specs(dataset, size, method, spec):
    benchmark = Benchmark(dataset, size)
    variant, = benchmark.variants([method], [0.125])
    assert variant.name == variant.spec == spec
    assert spec in benchmark.baseline_specs([0.125])


def test_named_baselines_use_requested_budget_and_deduplicate_group_members():
    benchmark = Benchmark("charades_sta", "8b")
    methods = ["novacov", "novacov+tec"]
    assert [v.name for v in benchmark.variants(methods, [0.2])] == [
        "novacov@0.2", "kv:window=4,comp=0:18,readers=all+novacov@0.2"]
    group = list(benchmark.baseline_specs([0.25]))
    assert [v.name for v in benchmark.variants(["baselines", *methods], [0.25])] == group


@pytest.mark.parametrize(("method", "size", "ratio", "message"), [
    ("streamingtom", "8b", 0.125, "unavailable"),
    ("semvid_v1", "9b", 0.125, "unavailable"),
    ("fastvid+tec", "4b", 0.125, "unavailable"),
    ("holitom", "4b", 0.2, "--variants holitom:tau="),
    ("baselines", "4b", 0.2, "baselines group"),
    ("novacov", "4b", 1.2, "retention fraction"),
])
def test_named_baselines_reject_unsupported_settings(method, size, ratio, message):
    with pytest.raises(ValueError, match=message):
        Benchmark("charades_sta", size).variants([method], [ratio])


def test_recorded_coverfold_names_resolve_to_the_published_selector():
    core = "v1x:inside=cover,eta=0,motion=v1,merge=all,alloc=uniform,beta=0,ahead=0@0.125"
    variant = Variant.parse(core)
    assert variant.name == core and variant.selector.name == "coverfold" and variant.selector.fold
    assert Variant.parse("v1x:inside=cover,eta=0,alloc=uniform@0.125").selector.gamma == 0
    with pytest.raises(ValueError):
        Variant.parse(core.replace("ahead=0", "ahead=1"))


def test_relative_profile_paths_and_concurrent_resume(tmp_path, monkeypatch):
    profile = tmp_path / "machine.toml"
    profile.write_text('[paths]\ndata_root="data"\nmodel_root="weights"\nartifact_root="out"\n')
    monkeypatch.setenv("TEC_ENV", str(profile))
    env = load_env()
    assert env.data_root == tmp_path / "data" and env.model_path("m") == tmp_path / "weights" / "m"
    run = env.run_dir("eval", "test")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: run_sweep.record_settings(run, {"decoder": "torchcodec"}), range(8)))
    with pytest.raises(ValueError):
        run_sweep.record_settings(run, {"decoder": "torchvision"})
    assert [p.name for p in run.iterdir()] == ["settings.json"]


def test_adding_a_baseline_keeps_the_original_method_specs(tmp_path, monkeypatch):
    env = Env("test", tmp_path, tmp_path, tmp_path)
    sample = SimpleNamespace(uid="q", video_id="v")
    monkeypatch.setattr(run_sweep, "load_env", lambda _: env)
    monkeypatch.setattr(run_sweep, "load_subset", lambda *_: [sample])
    monkeypatch.setattr(run_sweep, "build_engine", lambda *_, **kwargs: SimpleNamespace(patch_size=14))
    monkeypatch.setattr(run_sweep, "run_sweep", lambda *_, **kwargs: None)
    args = ["tec", "--benchmark", "charades_sta", "--shard", "0/1", "--tag", "test", "--variants"]
    for variant in ["coverfold@0.125", "novacov@0.125"]:
        monkeypatch.setattr(sys, "argv", [*args, variant])
        run_sweep.main()
    manifest = next(env.run_dir("eval", "charades_sta-4b").glob("manifest*.json"))
    assert json.loads(manifest.read_text())["specs"] == {v: v for v in ("coverfold@0.125", "novacov@0.125")}

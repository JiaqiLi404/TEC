"""Select the checkpoint, prompt and method settings for a benchmark."""

from __future__ import annotations

from dataclasses import dataclass

from ..eval.variants import Variant

SUBSETS = {"charades_sta": "charades_sta/test", "activitynet": "activitynet/test_v600",
           "videomme": "videomme/test", "longvideobench": "longvideobench/val"}
MODELS = {"4b": "Qwen3-VL-4B", "8b": "Qwen3-VL-8B", "9b": "Qwen3.5-9B"}
DEFAULT_METHODS = ("coverfold+tec",)
DEFAULT_RATIOS = (0.125,)
PAIRED_BASELINES = ("dtd", "novacov", "visionzip", "tome")
PAIRED_4B_BASELINES = ("streamingtom", "stcpruner")
STANDALONE_4B_BASELINES = ("divprune", "fastvid", "semvid_v1", "flashvid", "holitom", "infinipot", "hermes")
METHODS = ("full", "coverfold", "coverfold+tec", "baselines",
           *PAIRED_BASELINES, *PAIRED_4B_BASELINES, *STANDALONE_4B_BASELINES,
           *(f"{method}+tec" for method in PAIRED_BASELINES + PAIRED_4B_BASELINES))


@dataclass(frozen=True)
class Benchmark:
    dataset: str
    model_size: str

    @property
    def qa(self):
        return self.dataset in ("videomme", "longvideobench")

    @property
    def checkpoint(self):
        model = MODELS[self.model_size]
        if self.model_size == "9b":
            return model
        return model + ("-Instruct" if self.qa else "-Thinking")

    @property
    def prompt(self):
        return "timechat" if self.model_size == "9b" or self.dataset == "activitynet" else "v1"

    @property
    def decoder(self):
        return "torchvision" if self.dataset == "activitynet" else "torchcodec"

    def tec(self, ratio):
        """The future steps, layer range, readers and recurrent state used for CoverFold."""
        if self.model_size == "9b":
            if self.dataset == "longvideobench":
                return "window=4,comp=0:16,readers=stamps"
            readers = "text" if not self.qa and ratio == 0.125 else "all"
            return f"window=4,comp=0:32,readers={readers},state=main"
        if self.dataset == "activitynet":
            readers = "text" if self.model_size == "8b" else "all"
            return f"window=2,comp=12:18,readers={readers}"
        readers = "stamps" if self.dataset == "longvideobench" else "all"
        return f"window=4,comp=0:18,readers={readers}"

    def baseline_specs(self, ratios, method="baselines"):
        """Resolve a named baseline or the full group with the same benchmark settings."""
        paired = PAIRED_BASELINES + (PAIRED_4B_BASELINES if self.model_size == "4b" else ())
        available = paired + (STANDALONE_4B_BASELINES if self.model_size == "4b" else ())
        if method == "baselines":
            selected = available
            include_plain = include_tec = True
        else:
            selector = method.removesuffix("+tec")
            include_plain = selector == method
            include_tec = not include_plain
            if selector not in (paired if include_tec else available):
                choices = (*available, *(f"{name}+tec" for name in paired))
                raise ValueError(f"{method!r} is unavailable for {self.model_size}. Available baselines: {', '.join(choices)}")
            selected = (selector,)
        for ratio in ratios:
            if not 0 < ratio < 1:
                raise ValueError("a retention fraction must be between zero and one")
            if ratio not in (0.125, 0.25):
                if method == "baselines":
                    raise ValueError("the baselines group uses 0.125 and 0.25; select an individual method for another ratio")
                if method == "holitom":
                    raise ValueError("HoliTom has preset thresholds for 0.125 and 0.25; "
                                     f"set the threshold explicitly with --variants holitom:tau=<threshold>@{ratio:g}")
            for selector in selected:
                spec = selector
                if self.qa and selector in ("infinipot", "hermes"):
                    spec += "_rekv"
                if selector == "holitom":
                    spec += ":tau=0.65" if ratio == 0.125 else ":tau=0.8"
                if include_plain:
                    yield f"{spec}@{ratio:g}"
                if not include_tec or selector not in paired:
                    continue
                # Choose which retained tokens can read discarded evidence for this selector.
                readers = "all" if self.dataset == "charades_sta" and self.model_size != "9b" else "text"
                if selector == "tome":
                    readers = "stamps" if self.dataset == "longvideobench" else "all"
                hybrid = self.model_size == "9b"
                main_state = hybrid and not (self.dataset == "longvideobench" and selector == "tome")
                if main_state:
                    window, layers = 4, "0:32"
                elif hybrid:
                    window, layers = 4, "0:16"
                elif self.dataset == "activitynet":
                    window, layers = 2, "12:18"
                else:
                    window, layers = 4, "0:18"
                opts = [f"window={window}"]
                if selector in ("tome", "visionzip", "streamingtom"):
                    opts.append("fold=1")
                opts.append(f"comp={layers}")
                if readers != "text":
                    opts.append(f"readers={readers}")
                if main_state:
                    opts.append("state=main")
                yield f"kv:{','.join(opts)}+{spec}@{ratio:g}"

    def variants(self, methods=DEFAULT_METHODS, ratios=DEFAULT_RATIOS):
        ratios = tuple(ratios)
        variants = {}
        for method in methods:
            if method == "full":
                variants["full"] = Variant.parse("full")
                continue
            if method not in ("coverfold", "coverfold+tec"):
                for spec in self.baseline_specs(ratios, method):
                    if spec not in variants:
                        variants[spec] = Variant.parse(spec)
                continue
            for ratio in ratios:
                if not 0 < ratio < 1:
                    raise ValueError("a compression ratio must be between zero and one")
                spec = f"coverfold@{ratio:g}"
                if method == "coverfold+tec":
                    spec = f"kv:{self.tec(ratio)},fold=1+{spec}"
                variant = Variant.parse(spec)
                variant.name = f"{method}@{ratio:g}"
                variants[variant.name] = variant
        return list(variants.values())

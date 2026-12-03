"""Parse retention budgets, visual selectors and TEC ablation settings."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models.base import TEC_READERS
from ..selection.base import Selector, build_selector


KV_OPTIONS = ("window", "fold", "comp", "readers", "delay", "flush", "swap", "blind", "feed", "q8", "kvq",
              "textkv", "state", "withdraw")
TEXTKV = ("prune", "into_prune", "full")


@dataclass
class Variant:
    """A selector, token budget and optional TEC or cache-baseline settings."""

    name: str
    selector: Selector | None  # Cache baselines select tokens inside the model.
    ratio: float
    per_step: int | None = None  # A fixed number of visual tokens per step overrides the ratio.
    kv_stream: bool = False
    kv_window: int | None = None  # How many later steps can read discarded evidence.
    kv_fold: bool = False
    kv_comp: tuple[int, int] | None = None  # The half-open range of layers that can read that evidence.
    kv_readers: str = "text"
    kv_delay: int = 0
    kv_flush: bool = False  # Let the final step read evidence still waiting under a delay.
    kv_swap: bool = False  # Substitute discarded tokens from half a video away.
    kv_blind: tuple[int, int] | None = None  # Block text-to-visual attention in these layers.
    kv_feed: str = "all"
    kv_q8: bool = False  # Round the finished cache before answering.
    kv_quant: int | None = None  # Round each key and value as it enters the cache.
    kv_textkv: str | None = None  # Choose the donor of timestamp keys and values for the intervention.
    kv_state: str = "aux"  # Qwen3.5 can update a separate recurrent state or the main one.
    kv_withdraw: bool = False  # Stop the retained visual tokens at the TEC exit layer too.
    infinipot: str = ""
    hermes: str = ""

    spec: str = field(init=False)

    def __post_init__(self):
        self.spec = self.name

    @classmethod
    def parse(cls, text: str) -> "Variant":
        body, _, ratio = text.rpartition("@") if "@" in text else (text, "", "")
        per_step = None
        if ratio.endswith("t"):  # @<k>t: k visual tokens a step
            if not ratio[:-1].isdigit() or int(ratio[:-1]) < 1:
                raise ValueError(f"'{text}': a budget is a share (@0.125) or visual tokens a step (@1t)")
            per_step, ratio = int(ratio[:-1]), "0"
        if per_step is None and ratio and not 0 < float(ratio) <= 1:
            raise ValueError(f"invalid retention fraction in {text!r}")
        *stages, selector_spec = body.split("+")
        options: dict[str, str] = {}
        try:
            if len(stages) > 1 or (stages and not stages[0].startswith("kv:")):
                raise ValueError
            if stages:
                options = dict(item.split("=", 1) for item in stages[0][len("kv:"):].split(","))
            if set(options) - set(KV_OPTIONS) or (stages and "window" not in options):
                raise ValueError
            window = options.get("window")
            window = None if window in (None, "none") else int(window)
            if window is not None and window < 0:
                raise ValueError
            fold = int(options.get("fold", 0))
            if fold not in (0, 1):
                raise ValueError
            comp = tuple(int(x) for x in options["comp"].split(":")) if "comp" in options else None
            if comp is not None and (len(comp) != 2 or not 0 <= comp[0] < comp[1]):
                raise ValueError
            readers = options.get("readers", "text")
            if readers not in TEC_READERS or ("readers" in options and comp is None):
                raise ValueError
            delay = int(options.get("delay", 0))
            if delay < 0 or ("delay" in options and (comp is None or window is None)):
                raise ValueError
            flush, swap = int(options.get("flush", 0)), int(options.get("swap", 0))
            if flush not in (0, 1) or swap not in (0, 1) or (flush and not delay) or (swap and comp is None):
                raise ValueError
            blind = tuple(int(x) for x in options["blind"].split(":")) if "blind" in options else None
            if blind is not None and (len(blind) != 2 or not 0 <= blind[0] < blind[1] or comp is not None):
                raise ValueError
            feed, q8, textkv = options.get("feed", "all"), int(options.get("q8", 0)), options.get("textkv")
            if feed not in ("all", "kept") or q8 not in (0, 1) or (textkv is not None and textkv not in TEXTKV):
                raise ValueError
            kvq = int(options["kvq"]) if "kvq" in options else None
            if kvq is not None and (kvq not in (8, 4) or q8):
                raise ValueError
            if feed == "kept" and (comp is not None or swap or blind is not None):
                raise ValueError
            if textkv in ("prune", "into_prune") and comp is None or textkv == "full" and feed != "kept":
                raise ValueError
            state = options.get("state", "aux")
            if state not in ("aux", "main") or ("state" in options and comp is None):
                raise ValueError
            withdraw = int(options.get("withdraw", 0))
            if withdraw not in (0, 1) or (withdraw and (comp is None or kvq is not None or state != "aux")):
                raise ValueError
        except ValueError:
            raise ValueError(f"'{text}': the only stage before the selector is kv:window=W[,<option>=<value>,...] with the "
                             f"options {KV_OPTIONS}") from None
        if selector_spec in ("infinipot", "infinipot_rekv"):
            if stages:
                raise ValueError(f"'{text}': InfiniPot-V runs its own stream - no kv stage before it")
            return cls(name=text, selector=None, ratio=float(ratio) if ratio else 1.0, per_step=per_step,
                       infinipot="rekv" if selector_spec == "infinipot_rekv" else "stream")
        if selector_spec in ("hermes", "hermes_rekv"):
            if stages or per_step:
                raise ValueError(f"'{text}': HERMES runs its own stream at a share of the video - no kv stage, no @<k>t")
            return cls(name=text, selector=None, ratio=float(ratio) if ratio else 1.0,
                       hermes="rekv" if selector_spec == "hermes_rekv" else "stream")
        selector = build_selector(selector_spec)
        if stages and not fold and selector.name == "coverfold":
            selector.fold = False
        return cls(name=text, selector=selector, ratio=float(ratio) if ratio else 1.0, per_step=per_step, kv_stream=bool(stages),
                   kv_window=window, kv_fold=bool(fold), kv_comp=comp, kv_readers=readers, kv_delay=delay,
                   kv_flush=bool(flush), kv_swap=bool(swap), kv_blind=blind, kv_feed=feed, kv_q8=bool(q8),
                   kv_quant=kvq, kv_textkv=textkv, kv_state=state, kv_withdraw=bool(withdraw))

    @property
    def oracle(self) -> bool:
        return self.selector is not None and self.selector.oracle

import pytest
import torch

from src.tec.models.base import VisualTokens
from src.tec.models.qwen3 import GROUNDING_PROMPT, GROUNDING_PROMPTS, Qwen3Engine


def test_the_video_is_written_as_timestamped_frames_in_place_of_its_placeholder():
    class Processor:
        vision_start_token, video_token, vision_end_token = "<s>", "<v>", "<e>"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=True):
            return "user: <s><v><e> query\nassistant:" + ("" if enable_thinking else "<think></think>")

    tokens = VisualTokens(feats=torch.zeros(2, 2, 4), grid=(1, 2), times=torch.tensor([0.25, 1.25]), duration=2.0)
    engine = Qwen3Engine.__new__(Qwen3Engine)
    engine.processor, engine.stop_thinking, engine.template_kwargs = Processor(), False, {}
    frames = "<0.2 seconds><s><v><v><e><1.2 seconds><s><v><v><e>"
    assert engine.render_text("query", tokens) == f"user: {frames} query\nassistant:"
    engine.stop_thinking = True  # a thinking checkpoint: v1 closes the think block at once
    assert engine.render_text("query", tokens) == f"user: {frames} query\nassistant:</think>"
    engine.stop_thinking, engine.template_kwargs = False, {"enable_thinking": False}  # Qwen3.5: the template closes it
    assert engine.render_text("query", tokens) == f"user: {frames} query\nassistant:<think></think>"


def test_the_grounding_prompts_hold_the_query_once():
    assert GROUNDING_PROMPTS["v1"] == GROUNDING_PROMPT
    for prompt in GROUNDING_PROMPTS.values():  # a template may state the video's length (ExtremeWhenBench's)
        assert prompt.count("{query}") == 1 and "seconds" in prompt.format(query="a person opens a box", dur=3012.6)
    assert "a 3013-second long video" in GROUNDING_PROMPTS["ewb"].format(query="q", dur=3012.6)


def test_zero_timestamps_preserve_the_tokenized_field_width():
    from src.tec.models.base import VisualTokens
    from src.tec.models.qwen3 import stamp_text

    tokens = VisualTokens(feats=torch.zeros(9, 1, 1), grid=(1, 1), times=torch.tensor([4.3, 12.5] + [0.0] * 7), duration=9.0)
    assert stamp_text(tokens, 0) == "<4.3 seconds>" and stamp_text(tokens, 1, "zero") == "<00.0 seconds>"
    for gone in ("short", "every4"):
        with pytest.raises(ValueError):
            stamp_text(tokens, 0, gone)

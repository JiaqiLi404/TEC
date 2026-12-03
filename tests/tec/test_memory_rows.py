import torch

from src.tec.models.base import Prompt
from src.tec.models.qwen3 import Qwen3Engine, _causal, unread, video_chunks

VS, VE, VID = 901, 902, 900
IDS = torch.tensor([1, 2, 10, 11, VS, VID, VID, VE, 12, 13, 14, VS, VID, VID, VE, 50, 51])
END = 15


def test_video_chunks_follow_the_vision_end_markers():
    assert video_chunks(IDS[:END], VE) == [(0, 8), (8, 15)]


def test_a_memory_holds_every_text_position_of_the_video_part_and_the_kept_visual_tokens():
    engine = Qwen3Engine.__new__(Qwen3Engine)
    engine.device = torch.device("cpu")
    video_pos = (IDS == VID).nonzero(as_tuple=True)[0]
    prompt = Prompt(input_ids=IDS, video_pos=video_pos, position_ids=torch.zeros(3, len(IDS), dtype=torch.long),
                    next_position=len(IDS), query="q", query_embeds=torch.zeros(1, 4))
    rows = engine._rows(prompt, IDS == VID, END, torch.tensor([1, 2]))  # the second visual token of step 0, the first of step 1
    assert rows.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 14]


def test_a_block_can_hide_the_leaving_visual_tokens_from_some_of_its_readers():
    is_video = torch.tensor([0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0], dtype=torch.bool)
    kept = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], dtype=torch.bool)
    past, count = 6, 5
    leaving = is_video & ~kept  # positions 4 and 9
    text = unread(_causal(past, count, torch.float32, "cpu"), ~is_video[past:], leaving)
    visible = (text[0, 0] == 0).int()
    assert visible[:, 4].tolist() == [0, 0, 1, 1, 0]  # step 0's leaving token: hidden from the text, read by the visual ones
    assert visible[4, 9] == 0 and visible[3, 9] == 1  # the block's own leaving token: hidden from <ve>, itself sees itself
    assert visible[0, :6].tolist() == [1, 1, 1, 1, 0, 1]  # the stamp still reads the template, the text and the kept token
    seen = unread(_causal(past, count, torch.float32, "cpu"), is_video[past:] & kept[past:], leaving)
    assert (seen[0, 0] == 0).int()[:, 4].tolist() == [1, 1, 0, 1, 1]  # only the kept visual token is blind to it now
    assert torch.equal(unread(_causal(past, count, torch.float32, "cpu"), torch.zeros(count, dtype=torch.bool), leaving),
                       _causal(past, count, torch.float32, "cpu"))

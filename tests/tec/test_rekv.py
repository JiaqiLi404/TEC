import torch

from src.tec.models.rekv import (REKV_INIT, ReadCache, WindowCache, block_scores, comp_window_mask, rekv_choice, rekv_tail,
                                     retrieval_blocks, retrieve, window_mask, window_start)


def test_the_prompt_and_the_parser_are_rekvs():
    tail = rekv_tail("What is he holding?", ["a cup", "a pen", "a book", "a phone"])
    assert tail == ("\nQuestion: What is he holding?\nOptions:\n(A) a cup\n(B) a pen\n(C) a book\n(D) a phone\n"
                    "Only give the best option.<|im_end|><|im_start|>assistant\nBest option: (")
    assert rekv_tail("Q?", ["x", "y"], think_block=True).endswith("assistant\n<think>\n\n</think>\n\nBest option: (")
    assert REKV_INIT == "<|im_start|>system \nYou are a helpful assistant.<|im_end|><|im_start|>user "
    assert rekv_choice("B) a pen", 4) == 1 and rekv_choice(" C", 4) == 2 and rekv_choice("", 4) == 0  # empty reads as A
    assert rekv_choice(")", 4) is None and rekv_choice("E) x", 4) is None and rekv_choice("E) x", 5) == 4


def test_retrieval_blocks_keep_token_order_and_allow_empty_steps():
    owners = torch.tensor([-1, -1, 0, 1, 0, 1, 2, 2])
    kept = torch.tensor([True, True, False, True, False, True, True, False])
    opening, blocks = retrieval_blocks(owners, 4, kept)
    assert opening.tolist() == [0, 1]
    assert [block.tolist() for block in blocks] == [[], [3, 5], [6], []]
    _, full = retrieval_blocks(owners, 4)
    assert [block.tolist() for block in full] == [[2, 4], [3, 5], [6, 7], []]


def test_a_block_sees_the_opening_and_the_window_up_to_each_token():
    mask = window_mask(3, past=10, count=3, n_local=4, dtype=torch.float32)
    # the keys: the opening 0-2, the stream from window_start (7) to 9, the block 10-12
    assert window_start(3, 10, 4) == 7 and mask.shape == (1, 1, 3, 9)
    assert (mask[0, 0] == 0).int().tolist() == [[1, 1, 1, 1, 1, 1, 1, 0, 0],  # token 10: 7, 8, 9 and itself
                                                [1, 1, 1, 0, 1, 1, 1, 1, 0],  # token 11: 8, 9, 10 and itself
                                                [1, 1, 1, 0, 0, 1, 1, 1, 1]]  # token 12: 9, 10, 11 and itself


def test_the_window_cache_returns_the_window_and_keeps_every_block_apart():
    for offload in (True, False):
        cache = WindowCache(n_init=3, n_local=4, offload=offload)
        stream = torch.arange(15.0).view(1, 1, 15, 1)
        cache.begin(0)
        assert cache.update(stream[:, :, :3], stream[:, :, :3], 0)[0].flatten().tolist() == [0, 1, 2]  # the opening
        cache.begin(3)
        cache.update(stream[:, :, 3:10], stream[:, :, 3:10], 0)
        cache.begin(10)
        keys, values = cache.update(stream[:, :, 10:13], stream[:, :, 10:13], 0)
        assert keys.flatten().tolist() == [0, 1, 2, 7, 8, 9, 10, 11, 12] and torch.equal(keys, values)
        assert window_mask(3, 10, 3, 4, torch.float32).shape[-1] == keys.shape[-2]
        cache.begin(13)
        keys, _ = cache.update(stream[:, :, 13:], stream[:, :, 13:], 0)
        assert keys.flatten().tolist() == [0, 1, 2, 10, 11, 12, 13, 14]  # the window moved on
        assert [b.flatten().tolist() for b in cache.blocks_k[0]] == [list(range(3, 10)), [10, 11, 12], [13, 14]]


def test_a_question_scores_the_blocks_as_rekv_does_and_reads_the_best_in_time_order():
    torch.manual_seed(0)
    reps, query = torch.randn(10, 2, 4), torch.randn(6, 4)  # 2 key heads, 6 query heads in groups of 3
    expanded = reps.repeat_interleave(3, dim=1)  # ReKV's _from_group_kv: every key head repeated for its group
    assert torch.allclose(block_scores(reps, query), expanded.reshape(10, -1) @ query.reshape(-1), atol=1e-5)
    scores = torch.tensor([0.1, 0.9, 0.3, 0.8, 0.2])
    assert retrieve(scores, 2).tolist() == [1, 3] and retrieve(scores, 5).tolist() == [0, 1, 2, 3, 4]


def test_a_reading_cache_drops_or_keeps_what_the_question_adds():
    prefix, new = [torch.zeros(1, 1, 2, 1)], torch.ones(1, 1, 3, 1)
    dropping = ReadCache(prefix, prefix, store=False)
    assert dropping.update(new, new, 0)[0].shape[-2] == 5 and dropping.length(0) == 2
    keeping = ReadCache(prefix, prefix, store=True)
    keeping.update(new, new, 0)
    assert keeping.length(0) == 5 and prefix[0].shape[-2] == 2  # the memory's own tensors stay as they were


def test_the_window_cache_lends_a_blocks_pruned_rows_to_the_next_blocks_only():
    stream = torch.arange(20.0).view(1, 1, 20, 1)
    cache = WindowCache(n_init=2, n_local=100, offload=False, reach=1, exit=2)
    cache.begin(0)
    cache.update(stream[:, :, :2], stream[:, :, :2], 0)  # the opening (layer 0)
    cache.begin(2, torch.tensor([True, False, True, False]))  # block 0: rows 2-5, 3 and 5 pruned
    keys, _ = cache.update(stream[:, :, 2:6], stream[:, :, 2:6], 0)
    assert keys.flatten().tolist() == [0, 1, 2, 3, 4, 5] and cache.blocks_k[0][0].flatten().tolist() == [2, 4]
    assert cache.lent_length(0) == 2
    cache.begin(4, torch.tensor([True, True, False]))  # block 1: rows 6-8, 8 pruned; the stream holds 4 tokens
    keys, _ = cache.update(stream[:, :, 6:9], stream[:, :, 6:9], 0)
    assert keys.flatten().tolist() == [0, 1, 2, 4, 3, 5, 6, 7, 8]  # opening, window, lent by block 0, the block
    cache.begin(6)  # block 2, nothing pruned: block 0's rows are out of reach, block 1's still lent
    keys, _ = cache.update(stream[:, :, 9:11], stream[:, :, 9:11], 0)
    assert keys.flatten().tolist() == [0, 1, 2, 4, 6, 7, 8, 9, 10] and cache.recent_k[0].flatten().tolist() == [2, 4, 6, 7, 9, 10]
    above = WindowCache(n_init=2, n_local=100, offload=False, reach=1, exit=0)  # layer 0 is above this exit
    above.begin(0)
    above.update(stream[:, :, :2], stream[:, :, :2], 0)
    above.begin(2, torch.tensor([True, False]))
    keys, _ = above.update(stream[:, :, 2:3], stream[:, :, 2:3], 0)  # above the exit only what stays arrives, nothing lent
    assert keys.flatten().tolist() == [0, 1, 2] and above.lent_length(0) == 0


def test_the_window_cache_lends_nothing_beyond_the_block_with_reach_zero():
    stream = torch.arange(20.0).view(1, 1, 20, 1)
    cache = WindowCache(n_init=2, n_local=100, offload=False, reach=0, exit=2)
    cache.begin(0)
    cache.update(stream[:, :, :2], stream[:, :, :2], 0)
    cache.begin(2, torch.tensor([True, False, True, False]))  # block 0: rows 3 and 5 pruned, read inside the block only
    keys, _ = cache.update(stream[:, :, 2:6], stream[:, :, 2:6], 0)
    assert keys.flatten().tolist() == [0, 1, 2, 3, 4, 5] and cache.blocks_k[0][0].flatten().tolist() == [2, 4]
    cache.begin(4)  # block 1: block 0's pruned rows are out of reach at once
    keys, _ = cache.update(stream[:, :, 6:8], stream[:, :, 6:8], 0)
    assert cache.lent_length(0) == 0 and keys.flatten().tolist() == [0, 1, 2, 4, 6, 7]


def test_the_compensated_mask_lends_the_pruned_keys_to_the_readers_only():
    stay = torch.tensor([True, False, True, True])  # timestamp, pruned, kept, marker
    readable = torch.tensor([True, False, False, True])  # the text reads in this layer
    mask = comp_window_mask(n_init=2, past=5, stay=stay, lent=2, readable=readable, n_local=100, dtype=torch.float32)
    seen = (mask[0, 0] == 0).int()
    assert mask.shape == (1, 1, 4, 2 + 3 + 2 + 4)  # opening, stream 2-4, two lent keys, the block
    assert seen[:, :5].sum() == 20 and seen[:, 5:7].tolist() == [[1, 1], [1, 1], [0, 0], [1, 1]]
    assert seen[:, 7:].tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]]  # the kept row never sees the pruned
    closed = comp_window_mask(2, 5, stay, 2, torch.zeros(4, dtype=torch.bool), 100, torch.float32)
    assert (closed[0, 0] == 0).int()[:, 5:7].tolist() == [[0, 0], [1, 1], [0, 0], [0, 0]]  # outside a..b only the pruned row
    plain = comp_window_mask(2, 5, torch.ones(3, dtype=torch.bool), 0, torch.ones(3, dtype=torch.bool), 100, torch.float32)
    assert torch.equal(plain, window_mask(2, 5, 3, 100, torch.float32))  # nothing pruned, nothing lent: ReKV's own mask

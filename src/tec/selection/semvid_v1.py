"""Adapt the released SemVID selector to the shared evaluation interface."""

from __future__ import annotations

from .base import Selection, SelectionContext, Selector, register


class _UpstreamParams:
    """Attributes and helper methods the upstream selector reads from ``self``."""

    def __init__(self):
        self.fastvid_DySeg_c = 0
        self.fastvid_DySeg_tau = 0
        self.semantic_stage1_topk_segments = 0
        self.semantic_stage1_smooth_win = 1
        self.semantic_frame_weight_alpha = 0.7
        self.semantic_obj_ratio = 0.6
        self.semantic_mmr_lambda = 0.9
        self.semantic_min_tokens_per_frame = 0
        self.semantic_motion_query_beta = 0.5
        self.ablation_uniform_allocation = False
        self.ablation_use_semantic_selection = "semantic"
        self.semantic_retention_ratio = 0.125


def _bind_upstream():
    from src.models.models.modeling_qwen3_vl_semvid import Qwen3VLForConditionalGenerationSemVID as Upstream

    for name in ("_semantic_prune_video_region", "_allocate_integer_budget", "_allocate_integer_budget_with_cap",
                 "_mmr_select", "_fastvid_select_keep_indices_with_budget"):
        setattr(_UpstreamParams, name, getattr(Upstream, name))


@register("semvid_v1")
class SemVIDv1(Selector):
    reads_question = True

    def __init__(self):
        if not hasattr(_UpstreamParams, "_semantic_prune_video_region"):
            _bind_upstream()
        self.params = _UpstreamParams()

    def select(self, ctx: SelectionContext, budget: int) -> Selection:
        tokens = ctx.tokens
        feats = tokens.feats
        query = ctx.prompt.query_embeds
        # v1 normalises the word-piece vectors in the model dtype; a pooled long query is a 1-D vector.
        query = query / query.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if ctx.prompt.query_pooled:
            query = query[0]
        self.params.semantic_retention_ratio = budget / tokens.N
        _, keep, roles = self.params._semantic_prune_video_region(
            video_hidden_states=feats,
            frame_token_scores=feats.float().norm(dim=-1),
            frame_global_features=feats.mean(dim=1),
            query_embed=query,
            device=feats.device,
            return_coords=True,
        )
        info = {} if roles is None else {name: int(len(coords)) for name, coords in roles.items()}
        return Selection(keep.long(), info=info)

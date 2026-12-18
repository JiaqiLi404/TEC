<h1 align="center">SemVID · Keeping the Evidence Chain</h1>

<p align="center"><strong>Semantic Evidence Allocation for Training-Free Token Pruning in Video Temporal Grounding</strong><br>ECCV 2026</p>
<p align="center">
  <a href="https://arxiv.org/pdf/2603.05663">Paper (PDF)</a> &nbsp;·&nbsp;
  <a href="https://jiaqili404.github.io/TEC/semvid/">Project page</a> &nbsp;·&nbsp;
  <a href="#run-semvid">Run SemVID</a> &nbsp;·&nbsp;
  <a href="README.md">TEC / CoverFold</a>
</p>

Given a video and a question such as “When does the person take a bag from the cabinet?”, **SemVID** helps a frozen video-language model predict the start and end times. It keeps patches that show the bag, the hand reaching for it, and the scene between those moments. On ActivityNet Captions, Qwen3-VL-4B retains **95.4% of its full-token grounding score** with **12.5% of the visual tokens**, and prefill is **5.8× faster**.

## Grounding accuracy and prefill time

In [Table 6 of the paper](https://arxiv.org/html/2603.05663v4#S4.T6), SemVID keeps 1,307 of 10,460 visual tokens on Qwen3-VL-4B for ActivityNet Captions. Prefill measures the time to the first generated token, including token selection.

| Method | Visual tokens kept | Grounding mIoU ↑ | Prefill time ↓ | Speedup ↑ |
| --- | ---: | ---: | ---: | ---: |
| Full tokens | 100% | 40.33 | 1,263.4 ms | 1.0× |
| VisionZip | 12.5% | 19.89 | 895.2 ms | 1.4× |
| FastVID | 13.1% | 33.16 | 209.7 ms | 6.0× |
| **SemVID** | **12.5%** | **38.49** | **217.7 ms** | **5.8×** |

### Evaluation differences

The [SemVID row in the TEC results](README.md#results) uses the [same question-guided selector](src/tec/selection/semvid_v1.py). On ActivityNet Captions, Qwen3-VL-4B scores **38.49 mIoU** in the original evaluation and **38.96 mIoU** under the TEC settings. The two evaluations differ in both the visual input available before pruning and the budget used to prune it.

| Setting | SemVID evaluation | TEC evaluation |
| --- | --- | --- |
| Retention | Keeps 12.5% of the visual tokens | Counts timestamps and vision markers toward the same 12.5%, leaving fewer slots for visual tokens |
| Grounding resolution before pruning | Shares a [16,384-token visual budget](src/datasets/qwen_basic.py) across the video, so longer clips can receive fewer spatial patches per frame pair | Allows [up to 196 visual tokens per frame pair](tools/tec/run_sweep.py) regardless of clip length |
| ActivityNet split and prompt | Uses the [full `val_2` split](configs/_base_/datasets/activitynet_grounding.py) and the SemVID grounding prompt | Uses a [fixed subset of 600 videos](src/tec/data/samples.py) from `val_2` and the TimeChat grounding prompt |
| Video QA | Uses the released 7B Qwen2.5-VL or LLaVA-OneVision presets | Uses Qwen3-VL-4B-Instruct with ReKV retrieval on video sampled at 0.5 frames per second |

The two evaluators produced the same spatial grid for all **1,334 Charades-STA videos** and **397 of the 600 ActivityNet videos**. SemVID used a smaller grid on the other 203, with a median of **25% fewer spatial tokens per frame pair** in that group. For example, on an ActivityNet clip with 177 frame pairs, SemVID used **384 × 224** pixels (84 tokens per pair) and TEC used **448 × 256** (112 tokens). A small object can therefore occupy fewer patches before pruning. The split, prompt and budget also change, so the two scores do not isolate the effect of resolution.

For a matched accuracy comparison with CoverFold, use the [TEC benchmark presets](src/tec/config/benchmarks.py). SemVID’s prefill time above includes selecting patches with the question already available. The homepage timing table measures the time to update the cache as video arrives.

## Semantic token selection

To spend more of the token budget where an event unfolds, SemVID gives each frame a budget based on its match to the question and its change from neighboring frames. Then it chooses three kinds of patch within each frame. **Object** patches identify what the question refers to. **Motion** patches follow changes that help locate the event boundaries. **Context** patches connect those clues across frames. The model uses its original weights throughout.

![Two examples from the paper show which patches SemVID keeps as a person turns on a light or takes a bag from a cabinet. Blue marks objects, red marks motion, and yellow marks context.](docs/figures/semvid-evidence.png)

## Run SemVID

Choose a [configuration file](configs/SemVID) for the **method, model and benchmark**, then set the fraction of visual tokens to keep with `--retention-ratio`. The released SemVID configurations cover the following combinations.

| Backbone | Benchmarks |
| --- | --- |
| Qwen3-VL-4B or 8B | Charades-STA, ActivityNet Captions |
| Qwen2.5-VL-7B | Charades-STA, ActivityNet Captions, Video-MME |
| LLaVA-OneVision-7B | Video-MME, LongVideoBench |

For example, run Qwen3-VL-4B on [Charades-STA](docs/DATA.md#charades-sta) in the [shared Qwen3-VL environment](docs/INSTALLATION.md#qwen3-vl), keeping 12.5% of the visual tokens. Use `--model-path` to point the selected backbone to a local checkpoint.

```bash
conda activate tec
python tools/evaluate.py configs/SemVID/qwen3_vl_4b_charades.py \
  --data-root data --model-path checkpoints/Qwen3-VL-4B-Thinking \
  --gpus 1 --retention-ratio 0.125 --output-dir outputs/semvid-4b-charades-r125
```

Add `--sample-amount 1` to try one question. Use `0.25` for a 25% budget or `1.0` for full tokens. Give each configuration its own `--output-dir`, since the evaluator resumes completed questions in that directory. To change the dataset or backbone, choose the matching file, such as [8B on ActivityNet](configs/SemVID/qwen3_vl_8b_activitynet.py) or [Qwen2.5-VL on Video-MME](configs/SemVID/qwen2_5_vl_7b_videomme.py), and use its [checkpoint and environment](docs/INSTALLATION.md#choose-an-environment).

### Baselines

To switch to a baseline, replace the configuration path and use a fresh output directory. All released baseline presets use Charades-STA and accept the same `--retention-ratio` option.

| Backbone | Available baseline configs |
| --- | --- |
| Qwen3-VL-4B | [Random, fixed-interval or query-relevance sampling](configs/Baseline), [FastVID](configs/FastVID/qwen3_vl_4b_charades.py), [VisionZip](configs/VisionZip/qwen3_vl_4b_charades.py) |
| Qwen2.5-VL-7B | [FastVID](configs/FastVID/qwen2_5_vl_7b_charades.py), [VisionZip](configs/VisionZip/qwen2_5_vl_7b_charades.py), [ToMe](configs/ToME), [TokenSculpt](configs/TokenSculpt), [DART](configs/DART), [VScan](configs/VScan), [PruneVID](configs/PruneVID) |

```bash
python tools/evaluate.py configs/FastVID/qwen3_vl_4b_charades.py \
  --data-root data --model-path checkpoints/Qwen3-VL-4B-Thinking \
  --gpus 1 --retention-ratio 0.125 --output-dir outputs/fastvid-4b-charades-r125
```

### Ablations

To test what SemVID gains from allocating more tokens to some frames, give every frame the same share of the budget. To test within-frame selection instead, keep SemVID’s frame budgets and use FastVID to choose the patches. Add **one** of these overrides to the Qwen3-VL SemVID command above and change the output directory.

| Change | Command-line option |
| --- | --- |
| Allocate the budget evenly across frames | `--cfg-options script_args.model_hyper_parameters.ablation_uniform_allocation=True` |
| Use FastVID for within-frame selection | `--cfg-options script_args.model_hyper_parameters.ablation_use_semantic_selection=fastvid` |

### Scores and efficiency

For the Charades example, open `outputs/semvid-4b-charades-r125/eval_Charades-STA/scores.json` for temporal mIoU and recall. Multiple-choice benchmarks report accuracy. The Qwen3-VL SemVID results also record the average original and retained visual-token counts and estimated TFLOPs under `metrics.mean`.

To measure end-to-end time, prefix the evaluation command with Bash’s `time`. Run once at `--retention-ratio 1.0` and again at your chosen fraction with the same GPU and sample count. Use a fresh output directory for each run and compare the `real` times. This includes model loading, video decoding and answer generation. The [prefill times above](#grounding-accuracy-and-prefill-time) measure only time to the first answer token.

To see what survives pruning, the [evidence analysis](docs/ANALYSIS.md) compares the full and pruned model on the same questions. Evidence Retention measures how well the model preserves attention to query-relevant patches. Connectivity Strength measures attention between retained patches in adjacent frames.

## Citation

```bibtex
@inproceedings{li2026keeping,
  title={Keeping the evidence chain: Semantic evidence allocation for training-free token pruning in video temporal grounding},
  author={Li, Jiaqi and Zheng, Shuntian and Shen, Yixian and Huang, Jia-Hong and Lu, Xiaoman and Ni, Minzhe and Guan, Yu},
  booktitle={European Conference on Computer Vision},
  pages={549--567},
  year={2026},
  organization={Springer}
}
```

SemVID appears in the [ECCV proceedings](https://link.springer.com/chapter/10.1007/978-3-032-37095-2_30). The code is released under [Apache 2.0](LICENSE) with [upstream attributions](NOTICE). The models and datasets retain their respective licenses.

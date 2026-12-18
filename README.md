<p align="center">
  <a href="https://jiaqili404.github.io/TEC/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/figures/tec-logo-dark.svg">
      <img src="docs/figures/tec-logo.svg" width="220" alt="TEC logo, linking to the project page">
    </picture>
  </a>
</p>

<h1 align="center">TEC and CoverFold</h1>

<h5 align="center"><em>From Overhead to Memory: Consolidating Visual Evidence into Timestamps for Temporal-Aware Token Compression in Streaming Video LLMs</em></h5>

<h2 align="center"><a href="SemVID.md">SemVID</a> (ECCV26)</h2>
<h5 align="center"><em>Keeping the Evidence Chain: Semantic Evidence Allocation for Training-Free Token Pruning in Video Temporal Grounding</em></h5>
<p align="center">
  <a href="https://arxiv.org/abs/2611.41777"><img src="docs/figures/tec-arxiv.svg" height="25" alt="TEC paper on arXiv"></a>
  <a href="https://jiaqili404.github.io/TEC/"><img src="docs/figures/tec-project.svg" height="25" alt="TEC project page"></a>
  <a href="https://arxiv.org/pdf/2603.05663"><img src="docs/figures/semvid-arxiv.svg" height="25" alt="SemVID paper on arXiv"></a>
  <a href="https://jiaqili404.github.io/TEC/semvid/"><img src="docs/figures/semvid-project.svg" height="25" alt="SemVID project page"></a>
</p>

Qwen3-VL and Qwen3.5 insert timestamp tokens before each group of video frames. These tokens tell the model when events happen and are essential for temporal reasoning. Each timestamp starts as a text label with no visual features of its own, yet it takes up space in the cache. As **CoverFold** prunes redundant visual patches, **Timestamp Evidence Consolidation (TEC)** lets later timestamps retain details from those patches. The model can then answer questions and locate events in a video stream with a smaller cache and no extra training.

This repository also includes the official implementation of [SemVID](SemVID.md) and our adaptations of [FastVID](configs/FastVID), [VisionZip](configs/VisionZip) and [ToMe](configs/ToME) for video temporal grounding. SemVID uses the question to select visual cues that help pinpoint when an event starts and ends.

## Results

At a **12.5% video-token budget**, CoverFold matches NovaCov’s update speed and locates events more accurately. Adding TEC gives the highest grounding score among the compressed methods shown, with a small increase in update time.

<p align="center">
<a href="docs/figures/tec-tradeoff.png"><picture>
  <source media="(max-width: 600px)" srcset="docs/figures/tec-tradeoff-mobile.png">
  <img src="docs/figures/tec-tradeoff.png" width="670" alt="At a 12.5% budget, CoverFold reaches 49.13 mIoU at 41.0 ms per update and CoverFold + TEC reaches 53.05 at 45.3 ms. Offline SemVID reaches 48.41 mIoU.">
</picture></a>
</p>

*The plot pairs Charades-STA grounding scores from Table 1(a) with ten-minute update times from Table 1(c) for Qwen3-VL-4B. Farther left means faster updates. SemVID has its own panel because it sees the question and the full video before selecting patches.*

On one RTX 5090, CoverFold + TEC updates the ten-minute stream **4.6× faster** than full tokens. After one hour it uses **14.44 GiB** of GPU memory. The full-token run needs host memory to hold its cache.

<details>
<summary><strong>Streaming speed and memory</strong></summary>

Each update adds one second of video. The table reports token selection and language-model updates over the final minute, excluding vision encoding. Memory is measured at the end of the stream. See the [timing protocol in Appendix B.2](https://arxiv.org/html/2611.41777v1#A2.SS2).

| Method | 10 min · ms/update ↓ | 10 min · GPU GiB ↓ | 1 hour · ms/update ↓ | 1 hour · memory GiB ↓ |
| --- | ---: | ---: | ---: | ---: |
| Full tokens (100%) | 206.9 | 16.35 | 4,380.2† | 57.17† |
| DTD | 39.5 | 9.29 | 153.2 | 14.40 |
| StreamingTOM | 39.9 | 9.29 | 153.5 | 14.40 |
| NovaCov | 41.1 | 9.29 | 154.4 | 14.40 |
| ToMe | 42.6 | 9.29 | 156.3 | 14.40 |
| SemVID (offline) | — | — | — | — |
| **CoverFold (ours)** | 41.0 | 9.29 | 154.3 | 14.40 |
| **CoverFold + TEC (ours)** | 45.3 | 9.32 | 164.6 | 14.44 |

† The one-hour full-token run used an L40 with cache offloading. Its 57.17 GiB includes 8.38 GiB on the GPU and 48.79 GiB of cache on the host. The other entries use an RTX 5090 and report GPU memory. SemVID reports [offline prefill time](SemVID.md#grounding-accuracy-and-prefill-time) with the question already available.

</details>

<details>
<summary><strong>Temporal grounding and video question answering</strong></summary>

At 12.5%, CoverFold + TEC retains **94.7% of full-token mIoU** on Charades-STA (53.05 vs. 55.99). The released evaluator uses the 4B Thinking checkpoint to predict event boundaries and 4B Instruct to answer multiple-choice questions.

| Qwen3-VL-4B · 12.5% budget | Charades-STA mIoU ↑ | ActivityNet Captions mIoU ↑ | Video-MME accuracy ↑ | LongVideoBench accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| Full tokens (100%) | 55.99 | 42.81 | 66.81 | 61.11 |
| DTD | 39.07 | 34.82 | 58.52 | 52.95 |
| StreamingTOM | 38.93 | 36.56 | 54.37 | 52.73 |
| NovaCov | 44.02 | 39.13 | 60.63 | 56.39 |
| ToMe | 42.46 | 40.48 | 58.26 | 55.65 |
| SemVID (offline) | 48.41 | 38.96 | 56.78 | 55.35 |
| **CoverFold (ours)** | 49.13 | 40.76 | 60.97 | 57.22 |
| **CoverFold + TEC (ours)** | **53.05** | **42.01** | **61.82** | **57.97** |

| Qwen3-VL-4B · 25% budget | Charades-STA mIoU ↑ | ActivityNet Captions mIoU ↑ | Video-MME accuracy ↑ | LongVideoBench accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| Full tokens (100%) | 55.99 | 42.81 | 66.81 | 61.11 |
| DTD | 50.35 | 39.78 | 63.48 | 58.04 |
| StreamingTOM | 51.27 | 40.87 | 62.59 | 56.92 |
| NovaCov | 51.65 | 41.79 | 65.22 | 58.86 |
| ToMe | 52.04 | 43.06 | 63.59 | 59.54 |
| SemVID (offline) | 53.54 | 41.90 | 62.81 | 59.99 |
| **CoverFold (ours)** | 53.57 | 42.84 | 65.22 | 59.84 |
| **CoverFold + TEC (ours)** | **54.45** | **43.53** | **65.86** | **60.73** |

The scores are from [Table 1 of the TEC paper](https://arxiv.org/html/2611.41777v1#S4.T1). Bold marks the highest compressed score among the methods shown. The [evaluation guide](docs/EVALUATION.md#read-the-results) records differences between the published Video-MME scores and the released implementation’s runs. The [SemVID guide](SemVID.md#evaluation-differences) explains how its original grounding setup differs.

</details>

## Method

**CoverFold (ours)** reserves slots for patches that changed, such as a hand lifting a lid. It fills the remaining slots with patches that cover the scene, then folds similar discarded patches into the retained set.

**TEC** gives later timestamps a short window to read the original features of a discarded patch. This preserves detail without adding positions to the long-term cache. The same step works with [other pruning methods](#included-methods).

<p align="center"><img src="docs/figures/tec-evidence.png" width="696" alt="At four seconds, CoverFold merges a patch from a hand into a retained visual token. TEC also lets the five-second timestamp read the original detail before the patch is discarded."></p>

## Quick start

Run the 4B grounding model on Charades-STA with one CUDA GPU.

1. Follow the [installation guide](docs/INSTALLATION.md#choose-an-environment) to create the `tec` environment. Both evaluators support it for Qwen3-VL.
2. Download the [4B Thinking checkpoint](docs/INSTALLATION.md#model-checkpoints), then prepare the [Charades-STA videos and annotations](docs/DATA.md#charades-sta).
3. From the repository root, [run one question](docs/EVALUATION.md#run-one-question) with CoverFold and TEC at 12.5% retention.

   ```bash
   conda activate tec
   python -m tec run --benchmark charades_sta --model-size 4b \
     --methods coverfold+tec --ratios 0.125 --limit 1 --name charades-4b-tec-smoke
   ```

4. Choose a [model, benchmark and token budget](docs/EVALUATION.md#choose-a-configuration) to compare CoverFold with and without TEC on the full split.

## Included methods

<details>
<summary><strong>TEC streaming benchmarks</strong></summary>

The [benchmark presets](src/tec/config/benchmarks.py) cover Qwen3-VL (4B, 8B) and Qwen3.5 (9B). Choose a [baseline by name](docs/EVALUATION.md#baselines) or run an [ablation](docs/EVALUATION.md#ablations) to test a specific component.

| Method | Model sizes | Available comparisons |
| --- | --- | --- |
| **CoverFold (ours)**, **CoverFold + TEC (ours)** | 4B, 8B, 9B | Both methods and the full-token reference |
| DTD, NovaCov, VisionZip, ToMe | 4B, 8B, 9B | Each selector alone and with TEC |
| StreamingTOM, STC-Pruner | 4B | Each selector alone and with TEC |
| DivPrune, FastVID, SemVID, FlashVID, HoliTom, InfiniPot-V, HERMES | 4B | Standalone comparison rows |

</details>

<details>
<summary><strong>SemVID methods and backbones</strong></summary>

The [SemVID evaluator](SemVID.md#run-semvid) includes these presets. Its sampling baselines select tokens at random, at fixed intervals or by relevance to the question.

| Method presets | Supported backbones in the release |
| --- | --- |
| [SemVID](configs/SemVID) | Qwen3-VL-4B/8B, Qwen2.5-VL-7B, LLaVA-OneVision-7B |
| [Sampling baselines](configs/Baseline) | Qwen3-VL-4B |
| [FastVID](configs/FastVID), [VisionZip](configs/VisionZip) | Qwen3-VL-4B, Qwen2.5-VL-7B |
| [ToMe](configs/ToME), [TokenSculpt](configs/TokenSculpt), [DART](configs/DART), [VScan](configs/VScan), [PruneVID](configs/PruneVID) | Qwen2.5-VL-7B |

The [evidence analysis](docs/ANALYSIS.md) measures how pruning affects attention to relevant patches and connections between adjacent frames.

</details>

<details>
<summary>Repository layout</summary>

| Component | Location |
| --- | --- |
| CoverFold selection and TEC memory updates | [Selector](src/tec/selection/coverfold.py) · [Model implementations](src/tec/models) |
| Evaluation, presets and ablations | [Entry point](tec.py) · [Benchmark settings](src/tec/config/benchmarks.py) · [Ablation lists](configs/tec/exp) |
| SemVID evaluation and evidence analysis | [Evaluator](tools/evaluate.py) · [Method presets](configs/SemVID) · [Evidence metrics](analysis/evidence_metrics.py) |
| Code license and upstream credits | [Apache 2.0](LICENSE) · [Attributions](NOTICE) |

</details>

## Acknowledgements

We thank the Qwen team for releasing the video-language models used in this work and the Hugging Face Transformers contributors for the model implementations we build on. We also thank the authors of the [pruning methods](#included-methods) and [video benchmarks](docs/DATA.md) used in our comparisons.

## Citation

**TEC and CoverFold.** [arXiv:2611.41777](https://arxiv.org/abs/2611.41777)

```bibtex
@article{li2026overhead,
  title={From Overhead to Memory: Consolidating Visual Evidence into Timestamps for Temporal-Aware Token Compression in Streaming Video LLMs},
  author={Li, Jiaqi and Wang, Guangming and Zheng, Shuntian and Lu, Xiaoman and Pham, Hoang Hai and Zhang, Shuyan and Wen, Yue and Shen, Yixian and Chen, Yongbo and Gu, Sai and others},
  journal={arXiv preprint arXiv:2611.41777},
  year={2026}
}
```

**SemVID.** [ECCV 2026 proceedings](https://link.springer.com/chapter/10.1007/978-3-032-37095-2_30)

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

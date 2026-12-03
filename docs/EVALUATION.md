# Evaluate TEC and CoverFold

Use the streaming evaluator to compare token selection methods on temporal grounding and video question answering. For the official SemVID implementation, choose a model and dataset in the [SemVID guide](../SemVID.md#run-semvid).

## Choose a configuration

| Option | What to choose |
| --- | --- |
| `--model-size` | `4b` or `8b` for Qwen3-VL in the `tec` environment. Grounding uses the Thinking checkpoint and QA uses Instruct. Choose `9b` for Qwen3.5-9B in `tec-qwen35`. |
| `--benchmark` | `charades_sta` or `activitynet` for grounding. `videomme` or `longvideobench` for multiple-choice QA. |
| `--methods` | `coverfold` prunes and merges visual tokens. `coverfold+tec` also lets the model briefly attend to discarded tokens. `full` keeps all tokens. You can pass several names. |
| `--ratios` | Pass one or more fractions, such as `0.125` or `0.125 0.25`. The budget includes visual tokens, timestamps and vision markers. `full` runs once regardless of the ratios. |

By default, the evaluator runs **CoverFold + TEC at 12.5%** on the 4B model. To run **CoverFold alone** on Charades-STA, prepare the [environment](INSTALLATION.md#choose-an-environment) and [data paths](DATA.md#use-existing-files), then run this from the repository root.

```bash
conda activate tec
python -m tec run --model-size 4b --benchmark charades_sta \
  --methods coverfold --ratios 0.125 --name charades-4b
```

To compare against the unpruned model and see what TEC adds, change the last line to `--methods full coverfold coverfold+tec --ratios 0.125 0.25 --name charades-4b`. This evaluates five configurations on the same questions. To use a checkpoint stored elsewhere, keep its matching `--model-size` and pass `--model /path/to/checkpoint`.

The [benchmark presets](../src/tec/config/benchmarks.py) set the prompt and memory settings for each model and dataset. These training-free settings were compared on the evaluation splits. All benchmarks process one question at a time.

<details>
<summary>Implementation settings that differ from the paper</summary>

The presets preserve the settings used by the research implementation. When comparing a run with [Section 4.1](https://arxiv.org/html/2611.41777v1#S4.SS1) or [Appendix B.3](https://arxiv.org/html/2611.41777v1#A2.SS3), the following details matter.

| Setting | Released evaluator |
| --- | --- |
| Token budget | The main benchmarks calculate one budget for the video, subtract timestamp and marker tokens, then distribute visual slots across frame pairs. Online grounding uses a separate budget at each step. |
| CoverFold | Grounding and QA both use `gamma=0.4`, `kappa=0.5` and folding. Each step reserves one slot before computing its change quota. Discarded patches can fold into any retained patch. Section 4.1 describes a QA setting with `gamma=1` and folding disabled. |
| TEC memory | A window of four keeps discarded patches visible during the current step and the next four updates. For Qwen3-VL, ActivityNet uses layers 13–18 and a window of two. LongVideoBench uses layers 1–18 and only timestamps read the temporary memory. The [presets](../src/tec/config/benchmarks.py) specify the readers, layers and recurrent state for each backbone. |
| Grounding prompts and checkpoints | Qwen3-VL uses Thinking checkpoints for grounding, with the SemVID prompt on Charades-STA and TimeChat on ActivityNet. The QA benchmarks use Instruct checkpoints. |

</details>

### Run one question

Add `--limit 1` to any `run` command to evaluate the first question. Omit it for the full split. To check the files and print the resolved settings before loading the model, add `--check`.

### Read the results

The evaluator prints scores for the requested methods and questions, and saves each answer under `artifacts/runs/eval/<name>/`. Repeat the command to resume or add methods at the same settings. Use a new name when changing the model, benchmark or inference settings. To resume a run stored under a different group, pass its directory name with `--experiment`.

Grounding reports temporal mIoU and recall. An unparseable interval scores zero. QA reports accuracy. `keep%` measures the fraction of visual tokens retained, and `seq%` measures the retained fraction of the full input sequence. After running the five configurations above, compare methods at one budget with a paired difference against `full`. The 95% intervals resample whole videos.

```bash
python -m tec summarize eval/charades-4b --only @0.125 --reference full
```

The [homepage tables](../README.md#results) quote the published scores. For Qwen3-VL-4B on all 2,700 Video-MME questions, the archived research runs give the following accuracies.

| Method | 12.5% · paper | 12.5% · run | 25% · paper | 25% · run |
| --- | ---: | ---: | ---: | ---: |
| CoverFold (ours) | 60.97 | 59.52 | 65.22 | 64.56 |
| CoverFold + TEC (ours) | 61.82 | 60.30 | 65.86 | 64.74 |

The available runs do not establish the cause of these differences. Some other backbone, baseline and ablation scores also differ from the published tables. Use the evaluator’s own summary when reporting a new run.

<details>
<summary>Online grounding with a question partway through the video</summary>

To evaluate a question after its event and again at the end of the video, choose the online subset and Qwen3-VL-4B-Instruct. The step-wise budget counts only tokens that have arrived.

```bash
python -m tec run --subset charades_sta/test@online --model Qwen3-VL-4B-Instruct \
  --prompt timechat --decoder torchcodec --frame-tokens 196 --count-text --quota step \
  --variants-file configs/tec/exp/online_charades.txt --experiment online --name charades
python -m tec online charades --experiment online
```

</details>

## Baselines

Keep the model, benchmark and budget fixed, then change `--methods`. Append `+tec` to a supported selector to test the same selector with temporary memory.

| Model size | Selector names | Supports `+tec` |
| --- | --- | --- |
| 4B, 8B, 9B | `dtd`, `novacov`, `visionzip`, `tome` | Yes |
| 4B | `streamingtom`, `stcpruner` | Yes |
| 4B | `divprune`, `fastvid`, `semvid_v1`, `flashvid`, `holitom`, `infinipot`, `hermes` | Standalone only |

For example, compare NovaCov with and without TEC on Video-MME at 20% retention.

```bash
python -m tec run --model-size 4b --benchmark videomme \
  --methods novacov novacov+tec --ratios 0.2 --name videomme-4b
```

`--methods baselines` runs the model’s whole baseline set at `0.125`, `0.25` or both. Individual methods accept other fractions between zero and one. For HoliTom at a new budget, give the merge threshold explicitly, for example `--variants holitom:tau=0.7@0.2`. HERMES and InfiniPot select their QA retrieval mode automatically. `semvid_v1` runs the SemVID selector inside this streaming evaluator.

## Ablations

To isolate one change, replace `--methods` and `--ratios` with explicit variants. This example compares CoverFold with folding on and off, keeping the model, benchmark and budget fixed.

```bash
python -m tec run --model-size 4b --benchmark charades_sta --name charades-folding \
  --variants coverfold@0.125 coverfold:fold=0@0.125
```

To run a set of related comparisons, replace the `--variants` line with `--variants-file configs/tec/exp/coverfold_ablation.txt`. Each [variant file](../configs/tec/exp) lists the exact settings and budgets. Use a separate run name for each set.

| What to vary | Variant file and options |
| --- | --- |
| CoverFold frame budgets, spatial coverage and folding threshold | `coverfold_ablation.txt` on 4B Charades-STA |
| Which tokens can read discarded patches, in which layers and for how many steps | `tec_ablation.txt` on 4B Charades-STA |
| Budget accounting or timestamp information | `visual_budget.txt` with `--no-count-text`, or `zero_timestamps.txt` with `--stamps zero`, on 4B Charades-STA |
| Retention budget | `extra_budgets_<benchmark>.txt` on 4B. Use any of the four benchmark names above. |
| Qwen3.5 recurrent state | `hybrid_state.txt` on 9B Charades-STA or `hybrid_state_longvideobench.txt` on 9B LongVideoBench |
| Cache or weight precision | `kv_precision.txt`, or `int8_weights.txt` with `--weight-bits 8`, on 4B Charades-STA |
| Remove discarded tokens immediately | `withdrawal_charades_sta.txt`, `withdrawal_activitynet.txt` or `withdrawal_qa.txt` on the corresponding 4B benchmark |

## Streaming speed and memory

Use `latency` to measure how update time and GPU memory change as a stream grows. Choose `charades_sta` or `activitynet` as the clip source. The benchmark repeats one clip’s features to reach the requested duration in minutes. Use a fresh run name for each timing command.

```bash
python -m tec latency --model-size 4b --benchmark charades_sta \
  --methods full coverfold coverfold+tec --ratios 0.125 \
  --lengths 1 --name charades-4b-timing
```

For a baseline timing comparison, add `dtd`, `novacov` or either name with `+tec` to the same command. To compare one- and ten-minute streams, use `--lengths 1 10`. Read `artifacts/runs/latency/charades-4b-timing/variants.jsonl` for one row per method and duration. The command times selection and language-model updates separately, then adds them. For the compressed RTX 5090 entries on the homepage, the recorded comparison combines each selector’s mean time with a shared language-model time for its cache mode.

To time the one-hour full-token reference with its KV cache in host memory, use the custom timing mode. The reported run used an L40. For this case, add `held_gb` and `cache_gb` to obtain the combined GPU and host memory in Table 1(c).

```bash
python -m tec latency --subset activitynet/test_v600 --model Qwen3-VL-4B-Thinking \
  --variants full --lengths 60 --offload-full --name activitynet-4b-full-offload
```

| Field | Measurement |
| --- | --- |
| `step_ms` | Mean language-model update time over the final minute plus mean selection time per step |
| `total_ms` | Update time including the vision encoder |
| `held_gb` | End-of-stream GPU memory in GiB, after subtracting the benchmark’s input buffers |
| `peak_gb` | Peak GPU allocation in GiB during the language-model updates |

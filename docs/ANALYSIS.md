# Evidence Retention and Connectivity Strength

These diagnostics measure which evidence survives SemVID pruning and how strongly the retained patches connect adjacent frames.

## Metric definitions

- `compute_landing_distribution` traces the question’s evidence back through visual attention to individual patches.
- `compute_connectivity_strength` sums the attention between retained patches in consecutive frames, layer by layer.
- `compute_evidence_cross_entropy` compares the full-token and pruned evidence distributions.
- `evidence_retention_score` computes ER as `exp(-cross_entropy)` and scales it by 10,000 for display, matching the units in Table 1.

## Two-pass workflow

Run the instrumented Qwen3 model in the [SemVID environment](INSTALLATION.md#semvid) on the same [Charades-STA videos](DATA.md#charades-sta) for both passes. Keep the model, preprocessing, questions and analysis root fixed. Give each pass its own evaluation output directory so the evaluator scores both.

### 1. Generate the full-token reference

```bash
CUDA_VISIBLE_DEVICES=0 python tools/evaluate.py \
  configs/SemVID/qwen3_vl_4b_charades.py \
  --data-root data \
  --sample-amount 100 \
  --gpus 1 \
  --retention-ratio 1.0 \
  --output-dir outputs/analysis/qwen3_full \
  --analyze-evidence \
  --analysis-root analysis_outputs/qwen3_charades
```

The evaluator saves the full-token attention maps in `analysis_outputs/qwen3_charades/attention_map/`.

### 2. Run the pruned method

```bash
CUDA_VISIBLE_DEVICES=0 python tools/evaluate.py \
  configs/SemVID/qwen3_vl_4b_charades.py \
  --data-root data \
  --sample-amount 100 \
  --gpus 1 \
  --retention-ratio 0.125 \
  --output-dir outputs/analysis/qwen3_semvid_r0125 \
  --analyze-evidence \
  --analysis-root analysis_outputs/qwen3_charades
```

Each question gets its own metrics file.

```text
analysis_outputs/qwen3_charades/samples/<video_id>_<sample_hash>/attn_metrics.json
```

Each record contains the original sample ID, the raw ER cross-entropy, mean/per-layer CS, and per-transition connectivity values. The hash keeps full-token references separate when one video has multiple queries.

### 3. Aggregate the results

```bash
python analysis/evidence_metrics.py \
  analysis_outputs/qwen3_charades/samples \
  --output analysis_outputs/qwen3_charades/summary.json
```

The summary reports ER and CS for the selected questions. Use `er_samples` and `cs_samples` to check how many questions contributed to each score.

## Avoid stale references

Use a distinct `--analysis-root` whenever the backbone, dataset, preprocessing, or sample subset changes. To resume an interrupted reference pass, repeat its command with the same directories. To rebuild the reference from scratch, start with a fresh analysis root and a fresh output directory for each pass.

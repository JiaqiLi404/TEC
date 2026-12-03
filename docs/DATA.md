# Prepare the benchmarks

Both papers read the same video files and annotations. The commands below use Bash from the repository root and place files under `data/`.

## Charades-STA

Download the [30 fps Charades archive](https://drive.google.com/file/d/10NiCMo5KJcTo0nCr2_hUYC1V4nzP06Eq/view) from [OpenTAD’s video release](https://github.com/sming256/OpenTAD/blob/main/tools/prepare_data/charades/README.md#download-raw-videos) and save it as `Charades_v1_480_30fps.zip` in the repository root. Then extract the videos and fetch the 3,720 [Charades-STA](https://github.com/jiyanggao/TALL) test questions. The command uses the same annotation file as the published runs.

```bash
mkdir -p data/Charades/{rgb_videos_30fps_480,sta_annotation}
unzip -jn Charades_v1_480_30fps.zip '*.mp4' -d data/Charades/rgb_videos_30fps_480
curl -fL https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/resolve/3518d8e8c2c7c1ceec4b242afc07162bbafa33d8/charades_sta/charades_sta_test.txt \
  -o data/Charades/sta_annotation/charades_sta_test.txt
```

## ActivityNet Captions

[Request access](https://docs.google.com/forms/d/e/1FAIpQLSdxhNVeeSCwB2USAfeNWCaI9saVT6i2hpiiizVYfa3MsTyamg/viewform) to [OpenTAD’s ActivityNet videos](https://github.com/sming256/OpenTAD/blob/main/tools/prepare_data/activitynet/README.md#download-raw-videos). From the folder you receive, download `Anet_videos_15fps_short256.zip` to the repository root. This release uses 15 fps and a 256-pixel short side. Keep the `v_` prefix so video filenames match the IDs in `val_2.json` from [ActivityNet Captions](https://cs.stanford.edu/people/ranjaykrishna/densevid/). The TEC preset selects its 600 evaluation videos from these annotations.

```bash
mkdir -p data/ActivityNet/{captions,rgb_videos_15fps_short256}
curl -fL https://cs.stanford.edu/people/ranjaykrishna/densevid/captions.zip \
  -o data/ActivityNet/captions.zip
unzip -jn data/ActivityNet/captions.zip val_2.json -d data/ActivityNet/captions
unzip -jn Anet_videos_15fps_short256.zip '*.mp4' -d data/ActivityNet/rgb_videos_15fps_short256
```

## Video-MME

Download the [Video-MME test annotations and video archives](https://huggingface.co/datasets/lmms-eval/Video-MME/tree/main), then extract all videos into one directory so each `videoID` resolves to `data/VideoMME/data/<videoID>.mp4`. Both papers use video only for this benchmark.

```bash
hf download lmms-eval/Video-MME --repo-type dataset \
  --include 'videomme/*.parquet' 'videos_chunked_*.zip' --local-dir data/VideoMME
cp data/VideoMME/videomme/test-00000-of-00001.parquet data/VideoMME/
mkdir -p data/VideoMME/data
for part in data/VideoMME/videos_chunked_*.zip; do
  unzip -jn "$part" '*.mp4' -d data/VideoMME/data
done
```

## LongVideoBench

Accept the access terms on the [LongVideoBench dataset page](https://huggingface.co/datasets/longvideobench/LongVideoBench), then sign in with `hf auth login`. Download the validation questions and join the archive parts in order to extract the `videos/` directory. These files suffice for TEC’s video-only evaluation.

```bash
hf download longvideobench/LongVideoBench --repo-type dataset \
  --include 'lvb_val.json' 'videos.tar.part.*' --local-dir data/LongVideoBench
(cd data/LongVideoBench && cat videos.tar.part.* | tar -xf -)
```

For SemVID’s LongVideoBench preset, also download the subtitles and extract them into the same dataset root.

```bash
hf download longvideobench/LongVideoBench subtitles.tar --repo-type dataset --local-dir data/LongVideoBench
tar -xf data/LongVideoBench/subtitles.tar -C data/LongVideoBench
```

## Use existing files

If you already have the datasets, point both evaluators to the same parent directory. It should contain whichever of these directories you prepared.

```text
Charades/         sta_annotation/charades_sta_test.txt  ·  rgb_videos_30fps_480/<video_id>.mp4
ActivityNet/      captions/val_2.json                   ·  rgb_videos_15fps_short256/<video_id>.mp4
VideoMME/         test-00000-of-00001.parquet           ·  data/<videoID>.mp4
LongVideoBench/   lvb_val.json                          ·  videos/<video_path>  ·  subtitles/ (SemVID)
```

**CoverFold and TEC.** Copy the [default profile](../configs/tec/env/default.toml), then set `data_root`, `model_root` and `artifact_root` to your data, weights and output directory. Relative paths start at the profile’s directory. The evaluator reads `default.local.toml` automatically. To use a profile elsewhere, set `TEC_ENV` to its path.

```bash
cp configs/tec/env/default.toml configs/tec/env/default.local.toml
```

**SemVID.** Pass `--data-root /path/to/data` to `tools/evaluate.py` so the evaluator finds your annotations, videos and subtitles. If your files follow a different layout, change `eval_data_path`, `eval_video_folder` or `subtitle_folder` in the matching [dataset preset](../configs/_base_/datasets). Absolute paths take precedence. The loader writes a JSON cache next to text and Parquet annotations on first use, so give it write access there.

Once your data and checkpoint are ready, [run the first question](EVALUATION.md#run-one-question).

# Installation and model checkpoints

Use Linux or WSL2 with an NVIDIA GPU. The [README example](../README.md#quick-start) uses the first row below.

## Choose an environment

| Model or experiment | Environment | Python | Transformers |
| --- | --- | --- | --- |
| Qwen3-VL-4B or 8B with CoverFold, CoverFold + TEC or SemVID | [`tec`](#qwen3-vl) | 3.12 | 4.57.6 |
| Qwen3.5-9B with CoverFold or CoverFold + TEC | [`tec-qwen35`](#qwen35) | 3.12 | 5.10.2 |
| Original SemVID environment, including Qwen2.5-VL and LLaVA-OneVision | [`openvps`](#semvid) | 3.11 | 4.57.1 |

Clone the repository once, then install the environment for your row.

```bash
git clone https://github.com/JiaqiLi404/TEC.git
cd TEC
```

<a id="coverfold-and-tec"></a>

### Qwen3-VL

The [shared Qwen3-VL requirements](../requirements-qwen3vl.txt) support both evaluators. We tested both 4B and 8B on Charades-STA with full tokens, CoverFold, CoverFold + TEC and SemVID. The final command installs FlashAttention for SemVID. CoverFold and TEC use PyTorch’s built-in attention.

```bash
conda create -n tec python=3.12 ffmpeg=7 -c conda-forge -y
conda activate tec
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-qwen3vl.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

<a id="qwen35"></a>

### Qwen3.5-9B

The released Qwen3.5 presets use the Transformers 5 implementation of the model and its recurrent cache.

```bash
conda create -n tec-qwen35 python=3.12 ffmpeg=7 -c conda-forge -y
conda activate tec-qwen35
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-tec.txt "transformers==5.10.2"
```

The Qwen3.5 experiments also used `flash-linear-attention==0.5.0` and `causal-conv1d==1.6.1` for faster linear attention. To match the paper’s kernel setup, install them in `tec-qwen35`.

```bash
python -m pip install flash-linear-attention==0.5.0
python -m pip install causal-conv1d==1.6.1 --no-build-isolation
```

<a id="semvid"></a>

### Original SemVID environment

Use the [original SemVID requirements](../requirements.txt) for the published SemVID comparisons across backbones.

```bash
conda create -n openvps python=3.11 ffmpeg=7 -c conda-forge -y
conda activate openvps
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

## Model checkpoints

Download [Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) once. TEC reads the directory below by default. To reuse the weights in SemVID, pass `--model-path checkpoints/Qwen3-VL-4B-Thinking`.

```bash
hf download Qwen/Qwen3-VL-4B-Thinking --local-dir checkpoints/Qwen3-VL-4B-Thinking
```

Choose the model for the benchmark before downloading any other weights.

| Experiment | Checkpoint |
| --- | --- |
| Grounding with Qwen3-VL in either paper | [4B Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) or [8B Thinking](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) |
| Video QA and online evaluation with TEC on Qwen3-VL | [4B Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) or [8B Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) for QA. Online experiments use 4B Instruct. |
| Grounding and video QA with TEC on Qwen3.5 | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Additional SemVID backbones | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [LLaVA-OneVision-7B](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) |

TEC looks for each checkpoint under its Hugging Face model name, for example `checkpoints/Qwen3-VL-4B-Instruct/`. To reuse existing weights, set `model_root` in your [local profile](DATA.md#use-existing-files).

## Check the installation

```bash
ffmpeg -version
python -c "import torch, transformers; print(torch.__version__, transformers.__version__); print('CUDA', torch.version.cuda, 'visible GPUs', torch.cuda.device_count())"
```

Check the Transformers version against the table above. If no GPU appears, check `nvidia-smi` and `CUDA_VISIBLE_DEVICES`. Building the FlashAttention or causal-convolution extension from source requires a CUDA compiler compatible with the installed PyTorch build.

The SemVID paper used three 48 GB NVIDIA L40 GPUs. The quick start runs on one GPU. To try Qwen3-VL on a smaller card, you can lower the input resolution with `--cfg-options eval_args.total_pixels_token_length=8192` in the SemVID command. This halves the default per-video pixel budget and can change the grounding score.

Next, [prepare the videos](DATA.md) and [run one question](EVALUATION.md#run-one-question).

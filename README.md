# gala-6-vllm

vLLM patches that serve [GALA-6](https://huggingface.co/collections/InterpreticAI/gala-6), INTERPRETIC AI's long-context edition of Inkling 2 Mini, on NVIDIA RTX 5090 and RTX 3090 through the standard OpenAI-compatible API.

GALA-6 stores a compressed KV cache: 2.75 KiB per token instead of 18 KiB. Stock vLLM, stock HyperInkling, llama.cpp and MLX cannot load this layout. These patches add it: on top of vLLM v0.35.0 for the RTX 5090, and on top of the HyperInkling SM86 vLLM build for the RTX 3090.

## Requirements

| GPU | vLLM environment | Weights | Patch set |
|---|---|---|---|
| RTX 5090 (32 GB, SM120) | `vllm/vllm-openai:v0.35.0` (CUDA 13 or later) | [GALA-6-NVFP4](https://huggingface.co/InterpreticAI/GALA-6-NVFP4) | `patches/rtx5090/` |
| RTX 3090 (24 GB, SM86) | [HyperInkling](https://github.com/Pento95/HyperInkling) SM86 vLLM build (vLLM 0.34.0rc1 at commit `53c1d650c`); the stock `vllm/vllm-openai` image will not work | [GALA-6-W4A16-GPTQ](https://huggingface.co/InterpreticAI/GALA-6-W4A16-GPTQ) | `patches/rtx3090/` |

## Quick start

### Docker with read-only mounts (recommended, no image rebuild)

```bash
git clone https://github.com/INTERPRETIC/gala-6-vllm && cd gala-6-vllm
hf download InterpreticAI/GALA-6-NVFP4 --local-dir ~/models/GALA-6-NVFP4
hf download InterpreticAI/GALA-6-W4A16-GPTQ --local-dir ~/models/GALA-6-W4A16-GPTQ

# RTX 5090
GPU=rtx5090 MODEL_DIR=~/models/GALA-6-NVFP4 bash demo_serve.sh --docker

# RTX 3090: needs a HyperInkling SM86 vLLM image (vLLM 0.34.0rc1 at commit 53c1d650c);
# the stock vllm/vllm-openai image will not work
GPU=rtx3090 VLLM_IMAGE=<your-hyperinkling-sm86-image> MODEL_DIR=~/models/GALA-6-W4A16-GPTQ bash demo_serve.sh --docker
```

If vLLM inside the container is not at `/usr/local/lib/python3.14/dist-packages/vllm`, set `VLLM_SITE` to the installed `vllm` package path.

### Patch an existing environment

```bash
bash apply_patches.sh rtx5090        # or rtx3090; backs up the original files and byte-compiles the patched ones
GPU=rtx5090 MODEL_DIR=~/models/GALA-6-NVFP4 bash demo_serve.sh
```

To restore the original vLLM files:

```bash
bash apply_patches.sh rtx5090 --restore    # or rtx3090
```

## Query the server

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gala-6",
    "messages": [{"role": "user", "content": "Hello! Introduce yourself briefly."}],
    "max_tokens": 128
  }'
```

## demo_serve.sh options

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | `rtx5090` | `rtx5090` or `rtx3090` |
| `MODEL_DIR` | required | Path to the downloaded weights |
| `SERVED_NAME` | `gala-6` | Model name exposed by the API |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `MAX_MODEL_LEN` | `1048576` | Maximum context length |
| `MAX_NUM_BATCHED_TOKENS` | `2048` | Tokens scheduled per step (`--max-num-batched-tokens`) |
| `MAX_NUM_SEQS` | `32` (rtx5090), `16` (rtx3090) | Concurrent requests (`--max-num-seqs`) |
| `ENABLE_SPEC` | `1` | DSpark speculative decoding; set `0` if the weights have no `mtp.safetensors` |
| `VLLM_IMAGE` | `vllm/vllm-openai:v0.35.0` (rtx5090); none, required (rtx3090) | Image used with `--docker`; for rtx3090 set it to your HyperInkling SM86 image |

If startup reports that the KV cache is too small for `MAX_MODEL_LEN`, lower `MAX_MODEL_LEN`.

Any other `vllm serve` flags can be appended to the `demo_serve.sh` command line.

## Layout

```text
gala-6-vllm/
├── apply_patches.sh    # install or restore the patches
├── demo_serve.sh       # minimal launcher, direct or Docker with read-only mounts
└── patches/
    ├── rtx5090/        # SM120, vLLM v0.35.0 (8 files)
    └── rtx3090/        # SM86 (9 files)
```

## License

Apache 2.0. The patched files are modified vLLM sources and keep their original SPDX headers. Inkling 2 Mini is released by Thinking Machines Lab under Apache 2.0; see its [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/).

INTERPRETIC AI · [interpretic.ai](https://interpretic.ai) · [GALA-6 technical report](https://interpretic.ai/models/gala-6)

# freetoken (Docker image)

Unofficial, self-maintained **Docker image for [FreeToken](https://github.com/FlashML-org/FreeToken)** —
FlashML's edge-native Mixture-of-Experts (MoE) serving engine for running local LLMs
behind an OpenAI- and Anthropic-compatible API.

**Image:** [`yoolen/freetoken`](https://hub.docker.com/r/yoolen/freetoken) on Docker Hub.

> This is **not** an official FlashML release. It's a convenience container so FreeToken
> can run as an always-on service (e.g. a homelab LLM fallback) with a single
> `docker run` / compose file, and so it stays current without manual rebuilds.

## Trust model

The image is built **only from FreeToken's official GitHub release wheels**, at pinned
versions, from URLs verified to resolve before each build. The install mirrors upstream's
own [`install.sh`](https://github.com/FlashML-org/FreeToken/blob/main/install.sh):

- a fresh `uv` virtualenv on **Python 3.12** (matching the `cp312` wheel),
- **torch 2.14** (the cu130 build) from the PyTorch cu130 index,
- **flashinfer-python / -cubin / -jit-cache** pinned together to a single version,
- the prebuilt **freetoken kernel-cache** wheel.

No CUDA toolkit or `nvidia/cuda` base image is used: FreeToken compiles its kernels at
runtime via NVRTC from pip, and FlashInfer ships prebuilt kernels. The **NVIDIA driver is
supplied by the host** at runtime via the nvidia container runtime.

Because the build recipe (`Dockerfile` + `.github/workflows/build.yml`) lives in this
public repo, every image is reproducible from source.

## Quick start

```bash
docker run --gpus all \
  -e FREETOKEN_MODEL=/models/Qwen4-35B-A3B \
  -v /path/to/models:/models \
  -p 1919:1919 \
  yoolen/freetoken:v0.2.5
```

Point any OpenAI-compatible client at `http://<host>:1919/v1` (or an Anthropic client at
`/v1/messages`). Health / load status: `http://<host>:1919/health`.

### Configuration

| Env var | Required | Default | Meaning |
|---|---|---|---|
| `FREETOKEN_MODEL` | **yes** | — | model dir, `.gguf` file, or HF repo id |
| `FREETOKEN_HOST` | no | `0.0.0.0` | bind address |
| `FREETOKEN_PORT` | no | `1919` | bind port |
| `FREETOKEN_API_KEY` | no | *(off)* | require a bearer key on all routes except `/health` |

For model-specific tuning (MoE strategy, KV reserve, speculative decoding, etc.) pass the
relevant `ft serve` flags — see the
[FreeToken CLI docs](https://github.com/FlashML-org/FreeToken/blob/main/docs/cli.md).

## Automatic rebuilds

A scheduled GitHub Actions job checks for a new FreeToken release every day. When FlashML
publishes one, the image is rebuilt and republished automatically, tagged with the new
version (`vX.Y.Z`) and `latest`. You can also trigger a build manually
(**Actions → build-image → Run workflow**) or by pushing a `v*` tag.

## Requirements

- Linux x86_64, NVIDIA GPU, **driver r580+ (CUDA 13)**.
- A container runtime with GPU support (`--gpus all` / nvidia container toolkit).

## License

This repository's own content (Dockerfile, entrypoint script, tools, docs) is
licensed under the MITNC-1.1 license — see [LICENSE](LICENSE).

FreeToken itself is not relicensed by this. It is pulled from the official
release wheels and bundled in the built Docker image, and remains under its
own upstream license (Apache-2.0).

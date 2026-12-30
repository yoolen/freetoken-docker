#!/bin/sh
# FreeToken container entrypoint — starts the OpenAI/Anthropic-compatible API server.
#
# Required environment:
#   FREETOKEN_MODEL     model directory, a .gguf file, or a Hugging Face repo id
# Optional environment:
#   FREETOKEN_HOST      bind address            (default 0.0.0.0)
#   FREETOKEN_PORT      bind port               (default 1919)
#   FREETOKEN_API_KEY   require a bearer key on every route except /health
#   FREETOKEN_EXTRA_ARGS extra flags appended to `ft serve` (word-split), e.g.
#                       "--moe-cache-size 2048 --memory-ratio 0.95"
set -eu

if [ -z "${FREETOKEN_MODEL:-}" ]; then
    {
        echo "freetoken: FREETOKEN_MODEL is not set."
        echo "Point it at a model dir / .gguf / HF repo id, for example:"
        echo "  docker run --gpus all -e FREETOKEN_MODEL=/models/Qwen4-35B-A3B \\"
        echo "    -v /path/to/models:/models -p 1919:1919 yoolen/freetoken"
    } >&2
    exit 1
fi

HOST="${FREETOKEN_HOST:-0.0.0.0}"
PORT="${FREETOKEN_PORT:-1919}"

# Extra passthrough flags for `ft serve`. Intentionally unquoted below so the
# value word-splits into separate arguments. Empty by default = no behavior change.
EXTRA_ARGS="${FREETOKEN_EXTRA_ARGS:-}"

if [ -n "${FREETOKEN_API_KEY:-}" ]; then
    exec ft serve --model "${FREETOKEN_MODEL}" --host "${HOST}" --port "${PORT}" --api-key "${FREETOKEN_API_KEY}" ${EXTRA_ARGS}
else
    exec ft serve --model "${FREETOKEN_MODEL}" --host "${HOST}" --port "${PORT}" ${EXTRA_ARGS}
fi

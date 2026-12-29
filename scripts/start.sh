#!/usr/bin/env bash
# Start the server: OpenAI API on http://$HOST:$PORT, model name nemochonk-nano.
#
#   scripts/start.sh [extra flags for "vllm serve"]
#
# Listens on 127.0.0.1 only. To reach it from other machines set HOST=0.0.0.0 and API_KEY_FILE=/path/to/key
# (a file with one line). Waits until the server answers (first start: several minutes, kernels are compiled).
# Stop it with: docker stop nemochonk-gb10
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WAIT_SECONDS=${WAIT_SECONDS:-1800}
MIN_FREE_GIB=${MIN_FREE_GIB:-90}      # estimate: 0.70 of the memory plus the host side of the process

need git python3 curl
check_repo; check_device; check_docker
check_source
[ -x "$NEMO_HOME/venv/bin/vllm" ] || [ -L "$NEMO_HOME/venv/bin/vllm" ] || die "no Python environment in $NEMO_HOME. Run scripts/install.sh."
[ -f "$ENV_FILE" ] || die "$ENV_FILE is missing. Run scripts/install.sh."
[ -f "$MODEL_DIR/params.json" ] || die "no weights in $MODEL_DIR (params.json missing). Set MODEL_DIR."
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image missing. Run scripts/install.sh."
check_toolchain
if docker container inspect "$CONTAINER" >/dev/null 2>&1; then
  [ "$(docker container inspect -f '{{.State.Running}}' "$CONTAINER")" = false ] \
    || die "container '$CONTAINER' is already running."
  die "a stopped container '$CONTAINER' exists. Remove it with 'docker rm $CONTAINER' (its log goes with it)."
fi
if curl -s -o /dev/null --noproxy '*' -m 3 "http://127.0.0.1:$PORT/"; then die "port $PORT is already in use."; fi
free=$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
[ "$free" -ge "$MIN_FREE_GIB" ] || die "only $free GiB of memory available, about $MIN_FREE_GIB needed. Is another model loaded? (MIN_FREE_GIB overrides)"

run=(docker run -d --name "$CONTAINER" --gpus all --ipc=host --network host
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$NEMO_HOME:/work" -v "$MODEL_DIR:/model:ro"
  -v "$REPO_DIR/kernels:/kernels:ro" -v "$REPO_DIR/config:/config:ro"
  --env-file "$ENV_FILE"
  -e HF_HOME=/work/hfcache -e PYTHONPATH=/work/src -e VLLM_PLUGINS= -e PYTHONDONTWRITEBYTECODE=1
  -e TRITON_CACHE_DIR=/work/cache/triton -e VLLM_CACHE_ROOT=/work/cache/vllm
  -e FLASHINFER_WORKSPACE_BASE=/work/cache/flashinfer -e TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor
  -e CUDA_CACHE_PATH=/work/cache/nv
  -e HF_HUB_DISABLE_TELEMETRY=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1
  -w /work --entrypoint bash)
if grep -q '^GX_MTP_DRAFT_VOCAB=' "$ENV_FILE"; then
  [ -f "$DRAFT_FILE" ] || die "$ENV_FILE expects a token list, but $DRAFT_FILE is missing. Run scripts/install.sh again."
  run+=(-v "$DRAFT_FILE:/draft-ids.json:ro")
fi
if [ -n "${API_KEY_FILE:-}" ]; then
  [ -s "$API_KEY_FILE" ] || die "API_KEY_FILE is empty or missing."
  run+=(-v "$(realpath -- "$API_KEY_FILE"):/run/secrets/api-key:ro")
elif [ "$HOST" != 127.0.0.1 ] && [ "$HOST" != localhost ]; then
  warn "listening on $HOST without an API key: everyone who reaches this port can use the model."
fi
mapfile -d '' -t flags < <(python3 - "$REPO_DIR/config/serve-args.txt" <<'PY'
import shlex, sys
sys.stdout.write("".join(a + "\0" for a in shlex.split(open(sys.argv[1]).read(), comments=True)))
PY
)
[ "${#flags[@]}" -gt 10 ] || die "could not read config/serve-args.txt."

"${run[@]}" "$IMAGE" -c '
  if [ -f /run/secrets/api-key ]; then VLLM_API_KEY=$(cat /run/secrets/api-key); export VLLM_API_KEY; fi
  exec /work/venv/bin/vllm serve /model --served-model-name nemochonk-nano "$@"' bash \
  --host "$HOST" --port "$PORT" "${flags[@]}" "$@" >/dev/null
say "container '$CONTAINER' started, follow it with: docker logs -f $CONTAINER"

for ((t = 0; t < WAIT_SECONDS; t += 5)); do
  if [ "$(docker container inspect -f '{{.State.Running}}' "$CONTAINER")" != true ]; then
    docker logs --tail 40 "$CONTAINER" >&2
    die "the server stopped while starting, last lines above."
  fi
  if curl -sf -o /dev/null --noproxy '*' -m 3 "http://127.0.0.1:$PORT/health"; then
    say "READY on http://$HOST:$PORT after about $t s. Now run scripts/check.sh"; exit 0
  fi
  sleep 5
done
die "no answer after $WAIT_SECONDS s. The container is still running, look at: docker logs $CONTAINER"

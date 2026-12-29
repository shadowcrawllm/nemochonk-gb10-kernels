#!/usr/bin/env bash
# Switches the output sieve on. Run once after install.sh; takes about ten minutes.
#
#   scripts/calibrate.sh
#
# 1. builds the kernel (nvcc from the image, else from this machine; NVCC overrides)
# 2. starts the server once, lets it write short texts and records the vectors in front of the output layer
# 3. computes the 32 main directions from them and writes $NEMO_HOME/gb10.env again
#
# The recording stays in $NEMO_HOME/sieve/vectors.pt. It only contains traces of the sample texts below;
# you can delete it afterwards.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need curl python3; check_repo; check_device; check_docker; check_source
[ -f "$MODEL_DIR/params.json" ] || die "no weights in $MODEL_DIR (params.json missing). Set MODEL_DIR."
docker container inspect "$CONTAINER" >/dev/null 2>&1 && die "container '$CONTAINER' exists. Stop and remove it first."
mkdir -p "$SIEVE_DIR"
if [ -e "$SIEVE_DIR/vectors.pt" ]; then die "$SIEVE_DIR/vectors.pt is left from an earlier run. Delete it or move it away first."; fi

say "[1/3] building the kernel"
if docker run --rm --entrypoint bash -v "$REPO_DIR/kernels:/kernels:ro" -v "$SIEVE_DIR:/out" "$IMAGE" -c \
     'command -v nvcc >/dev/null && nvcc --list-gpu-arch 2>/dev/null | grep -q compute_121 && OUT=/out bash /kernels/output_sieve/build.sh'; then :
else
  nvcc=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
  [ -x "$nvcc" ] || die "no nvcc for sm_121a in the image or on this machine. Install the CUDA toolkit or set NVCC."
  OUT=$SIEVE_DIR NVCC=$nvcc bash "$REPO_DIR/kernels/output_sieve/build.sh" || die "building the sieve failed."
fi

say "[2/3] recording"
rec=$NEMO_HOME/record.env
write_env no-sieve >/dev/null
sed 's/^GX_SPEICHER_KUNDEN=.*/GX_SPEICHER_KUNDEN=gx_mitschnitt/; /^GX_DELTA/d' "$NEMO_HOME/gb10.env" > "$rec"
echo "GX_MITSCHNITT=/work/sieve/vectors.pt" >> "$rec"
trap 'docker stop "$CONTAINER" >/dev/null 2>&1 || true' EXIT
ENV_FILE=$rec HOST=127.0.0.1 API_KEY_FILE='' "$SCRIPT_DIR/start.sh"
python3 - "http://127.0.0.1:$PORT" <<'PY' || die "the server did not answer."
import concurrent.futures as cf, json, sys, urllib.request
topics = ["how a refrigerator works", "the history of the printing press", "a short story about a lighthouse", "how to bake bread",
          "why the sky is blue", "the rules of chess", "a Python function that parses dates, with tests",
          "a SQL query for monthly sales, explained", "wie ein Kernkraftwerk funktioniert", "eine Bewerbung als Tischler",
          "the proof that there are infinitely many primes", "un resumen de la fotosíntesis", "a bash script that rotates logs",
          "how vaccines work", "a polite complaint letter", "what a tensor is"]
def ask(i):
    body = {"model": "nemochonk-nano", "messages": [{"role": "user", "content": "Write about: " + topics[i % len(topics)]}],
            "max_tokens": 700, "temperature": 1.0, "seed": i}
    r = urllib.request.Request(sys.argv[1] + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1200))["usage"]["completion_tokens"]
with cf.ThreadPoolExecutor(8) as p:
    print("     ", sum(p.map(ask, range(32))), "tokens written")
PY
[ -s "$SIEVE_DIR/vectors.pt" ] || die "nothing was recorded, look at: docker logs $CONTAINER"
docker stop "$CONTAINER" >/dev/null
docker rename "$CONTAINER" "$CONTAINER-calibration-$(date +%s)"
trap - EXIT

say "[3/3] main directions"
docker run --rm --network none --entrypoint /work/venv/bin/python -v "$NEMO_HOME:/work" -v "$MODEL_DIR:/model:ro" \
  -v "$REPO_DIR/kernels:/kernels:ro" "$IMAGE" \
  /kernels/output_sieve/make_directions.py /work/sieve/vectors.pt /model alle /work/sieve/richtungen.pt \
  || die "computing the directions failed."
write_env
say "CALIBRATED. Next: scripts/start.sh"
say "You can delete $SIEVE_DIR/vectors.pt and the stopped container '$CONTAINER-calibration-...'."

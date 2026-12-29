# Shared settings for install.sh, start.sh, calibrate.sh and check.sh (sourced, not run).
# Everything in capitals can be overridden from the environment, except the pinned versions.
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk-gb10}                            # fork, venv, caches; mounted at /work
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}     # downloaded weights; mounted read-only at /model
CONTAINER=${CONTAINER:-nemochonk-gb10}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
FORK_URL=${FORK_URL:-https://github.com/mistral/Mistral5-NemoChonk-Preview.git}

# Pinned: the kernels and patches were only tested against exactly these.
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
IMAGE=vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1
HUMMING_VERSION=0.1.20
NVRTC_VERSION=13.0          # the compiler Humming uses inside the image, NOT the "CUDA Version" of nvidia-smi
TESTED_DRIVER=595
DRAFT_K=49152
VOCAB=262144

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
SRC=$NEMO_HOME/src
ENV_FILE=${ENV_FILE:-$NEMO_HOME/gb10.env}
SIEVE_DIR=$NEMO_HOME/sieve                                               # library and main directions of the output sieve
DRAFT_FILE=$NEMO_HOME/draft-ids.json

say()  { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

need() { local t; for t in "$@"; do command -v "$t" >/dev/null 2>&1 || die "'$t' is not installed."; done; }

# Writes $NEMO_HOME/gb10.env from config/deployed.env. Leaves out what is not there yet: the short draft head
# without a token list, the output sieve before scripts/calibrate.sh has run ("no-sieve" leaves it out anyway).
write_env() {
  local draft=0 sieve=0
  [ -f "$DRAFT_FILE" ] && draft=1
  [ "${1:-}" != no-sieve ] && [ -s "$SIEVE_DIR/_sieb_C.so" ] && [ -s "$SIEVE_DIR/richtungen.pt" ] && sieve=1
  python3 - "$REPO_DIR/config/deployed.env" "$NEMO_HOME/gb10.env" $draft $sieve <<'PY'
import sys
src, dst, draft, sieve = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1"
off = ([] if draft else ["GX_MTP_DRAFT_VOCAB"]) + ([] if sieve else ["GX_AUSGABE"]) + ([] if sieve and draft else ["GX_KOPF"])
clients = [c for c, on in (("gx_ausgabe", sieve), ("gx_delta", True), ("gx_kopf", sieve and draft)) if on]
out = []
for line in open(src):
    if any(line.startswith(p) for p in off):
        continue
    if line.startswith("GX_SPEICHER_KUNDEN="):
        line = "GX_SPEICHER_KUNDEN=" + ",".join(clients) + "\n"
    out.append(line.replace("=/kernels/output_sieve/", "=/work/sieve/"))
open(dst, "w").writelines(out)
print("      short draft head: " + ("on" if draft else "off, no token list"))
print("      output sieve: " + ("on" if sieve else "off until scripts/calibrate.sh has run"))
PY
}

check_repo() {
  [ -f "$REPO_DIR/config/deployed.env" ] && [ -d "$REPO_DIR/kernels/zero_skip" ] \
    || die "$REPO_DIR is not this repository (config/ or kernels/ missing). Set REPO_DIR."
}

check_device() {
  local arch gpu driver
  arch=$(uname -m)
  [ "$arch" = aarch64 ] || die "this machine is '$arch'. The setup only runs on a DGX Spark / GB10 (aarch64)."
  need nvidia-smi
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || die "nvidia-smi failed. Is the NVIDIA driver loaded?"
  [ "$gpu" = "NVIDIA GB10" ] || die "GPU is '${gpu//$'\n'/, }', expected exactly one 'NVIDIA GB10'. The kernels are built for sm_121."
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true)
  [ "${driver%%.*}" = "$TESTED_DRIVER" ] || warn "driver $driver has not been tested (tested: $TESTED_DRIVER)."
}

check_docker() {
  need docker
  docker info >/dev/null 2>&1 || die "cannot talk to Docker. Is it running, and may this user use it?"
}

# Humming changes the layout of both expert tables from CUDA 13.2 on. What counts is the compiler library
# inside the image. With another one the kernels would read the weights wrongly, so this is a hard stop.
check_toolchain() {
  local out hum rtc
  out=$(docker run --rm --entrypoint python3 "$IMAGE" -c '
import importlib.metadata as m
from humming.jit.compiler import NVRTCCompiler
print("TOOLCHAIN", m.version("humming-kernels"), NVRTCCompiler.signature().split("+")[1])') \
    || die "could not read the Humming and CUDA compiler versions from the image."
  read -r _ hum rtc <<<"$(grep '^TOOLCHAIN ' <<<"$out" || true)"
  [ "${hum:-}" = "$HUMMING_VERSION" ] || die "Humming in the image is '${hum:-unknown}', expected $HUMMING_VERSION."
  [ "${rtc:-}" = "$NVRTC_VERSION" ] || die "CUDA compiler in the image is '${rtc:-unknown}', expected $NVRTC_VERSION. From 13.2 on Humming stores the expert tables differently and the kernels here must stay off."
}

# --- identity of the source tree, as git tree ids. Nothing here touches the fork's own index. ---
# $1 = "expected": pinned commit plus all patches; $1 = "actual": what is on disk now (ignored files left out)
tree_id() {
  local idx rc=0 p
  idx=$(mktemp -d) || return 1
  (
    export GIT_INDEX_FILE=$idx/index
    cd "$SRC" || exit 1
    git read-tree "$FORK_COMMIT" || exit 1
    if [ "$1" = expected ]; then
      for p in "$REPO_DIR"/patches/[0-9][0-9][0-9][0-9]-*.diff; do
        git apply --cached --whitespace=nowarn "$p" || { echo "patch does not apply: $(basename "$p")" >&2; exit 1; }
      done
    else
      git add -A . || exit 1
    fi
    git write-tree
  ) || rc=1
  rm -rf -- "$idx"
  return $rc
}

check_source() {
  [ -d "$SRC/.git" ] || die "$SRC is missing. Run scripts/install.sh first."
  local head want have
  head=$(git -C "$SRC" rev-parse HEAD)
  [ "$head" = "$FORK_COMMIT" ] || die "$SRC is at commit $head, expected $FORK_COMMIT."
  want=$(tree_id expected) || die "the patches do not apply to $FORK_COMMIT."
  have=$(tree_id actual) || die "cannot read the state of $SRC."
  [ "$want" = "$have" ] || die "$SRC differs from the pinned commit plus patches. Look at it with: git -C '$SRC' status"
}

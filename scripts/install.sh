#!/usr/bin/env bash
# From nothing to a ready installation on one DGX Spark (GB10).
#
#   scripts/install.sh [--draft-ids FILE] [--source-only]
#
# 1. checks the machine
# 2. fetches Mistral's vLLM fork at the pinned commit into $NEMO_HOME/src and applies all patches in order
# 3. writes $NEMO_HOME/gb10.env from config/deployed.env
# 4. pulls the container image (about 52 GB), checks its versions, builds the Python environment on top
#
# --draft-ids FILE  token list from tools/make_draft_ids.py. Without it the short draft head (0005) is switched off;
#                   everything else works the same. You can run install.sh again later with a list.
# --source-only     stop after step 3 (no Docker needed)
#
# Safe to run again: finished steps are recognised. It never overwrites changes of yours in the fork.
# Weights are not downloaded; put them in $MODEL_DIR yourself (see README, Licence).
# Based on the install script of tonyd2wild's E32 recipe.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DRAFT= SOURCE_ONLY=0
while [ $# -gt 0 ]; do
  case $1 in
    --draft-ids) [ $# -ge 2 ] || die "--draft-ids needs a file."; DRAFT=$2; shift 2;;
    --source-only) SOURCE_ONLY=1; shift;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0;;
    *) die "unknown option '$1' (see --help)";;
  esac
done

say "[1/4] checking this machine"
need git python3 curl
check_repo
check_device
if [ $SOURCE_ONLY = 0 ]; then check_docker; fi
if [ -n "$DRAFT" ]; then
  python3 - "$DRAFT" "$DRAFT_K" "$VOCAB" <<'PY' || die "$DRAFT is not a usable token list. Build one with tools/make_draft_ids.py."
import json, sys
path, k, vocab = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
try:
    ids = json.load(open(path))
except (OSError, ValueError) as e:
    sys.exit(f"cannot read it: {e}")
if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < vocab for t in ids):
    sys.exit(f"expected a JSON list of token ids from 0 to {vocab - 1}")
if len(ids) != k or len(set(ids)) != k:
    sys.exit(f"expected {k} different ids, found {len(ids)} ({len(set(ids))} different)")
PY
fi

say "[2/4] fork at ${FORK_COMMIT:0:12} plus patches"
mkdir -p "$NEMO_HOME"
if [ ! -e "$SRC" ]; then
  # Build it next to the target and rename at the end, so an interrupted download leaves no half tree behind.
  tmp=$(mktemp -d "$NEMO_HOME/.src.XXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  git -C "$tmp" init -q
  git -C "$tmp" remote add origin "$FORK_URL"
  git -C "$tmp" fetch -q --depth 1 origin "$FORK_COMMIT" || die "cannot fetch commit $FORK_COMMIT from $FORK_URL."
  git -C "$tmp" -c advice.detachedHead=false checkout -q "$FORK_COMMIT"
  chmod 755 "$tmp"
  mv -T -- "$tmp" "$SRC"
  trap - EXIT
fi
[ -d "$SRC/.git" ] || die "$SRC exists but is not a git clone. Move it away or set NEMO_HOME."
head=$(git -C "$SRC" rev-parse HEAD)
[ "$head" = "$FORK_COMMIT" ] || die "$SRC is at commit $head, the patches need $FORK_COMMIT. Move it away or set NEMO_HOME."
want=$(tree_id expected) || die "the patches do not apply to $FORK_COMMIT."
have=$(tree_id actual)
if [ "$have" = "$want" ]; then
  say "      patches already applied"
elif [ "$have" = "$(git -C "$SRC" rev-parse "$FORK_COMMIT^{tree}")" ]; then
  for p in "$REPO_DIR"/patches/[0-9][0-9][0-9][0-9]-*.diff; do
    git -C "$SRC" apply --whitespace=nowarn "$p" || die "patch failed: $(basename "$p")"
    say "      applied $(basename "$p")"
  done
  check_source
else
  die "$SRC has changes that are not from this repository (or only some of the patches). Move it away or set NEMO_HOME."
fi

say "[3/4] writing $ENV_FILE"
if [ -n "$DRAFT" ]; then
  [ "$DRAFT" -ef "$DRAFT_FILE" ] || install -m 600 -- "$DRAFT" "$DRAFT_FILE"
fi
write_env
if [ $SOURCE_ONLY = 1 ]; then say "SOURCE_DONE (stopped after step 3 as asked)"; exit 0; fi

say "[4/4] image and Python environment"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  root=$(docker info -f '{{.DockerRootDir}}')
  free=$(df -P -BG "$root" 2>/dev/null | awk 'NR==2 {sub("G","",$4); print $4}' || true)
  if [ -n "$free" ] && [ "$free" -lt 60 ]; then die "only $free GB free in $root, the image needs about 52 GB."; fi
  docker pull "$IMAGE"
fi
check_toolchain
mkdir -p "$NEMO_HOME/cache" "$NEMO_HOME/hfcache"
# The environment reuses torch, FlashInfer and Humming from the image. pip is held to exactly the image's versions.
docker run --rm --network host -v "$NEMO_HOME":/work --entrypoint bash \
  -e PIP_CACHE_DIR=/work/cache/pip -e VLLM_USE_PRECOMPILED=1 \
  -e VLLM_PRECOMPILED_WHEEL_COMMIT="$PRECOMPILED_COMMIT" -e VLLM_MAIN_CUDA_VERSION=13.2 "$IMAGE" -c '
  set -e
  git config --global --add safe.directory /work/src
  if [ ! -x /work/venv/bin/pip ]; then
    if command -v uv >/dev/null; then uv venv --seed --system-site-packages --python /usr/bin/python3 /work/venv
    else python3 -m venv --system-site-packages /work/venv; fi
  fi
  python3 - > /work/constraints.txt <<PY
import importlib.metadata as m
for n in ("apache-tvm-ffi flashinfer-cubin flashinfer-python humming-kernels numpy nvidia-cutlass-dsl tilelang torch "
          "torchaudio torchvision transformers triton xgrammar").split():
    try: print(f"{n}=={m.version(n)}")
    except m.PackageNotFoundError: pass
PY
  cd /work/src
  /work/venv/bin/pip install -q "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8"
  nice -n 10 /work/venv/bin/pip install -q -e . --no-build-isolation -c /work/constraints.txt
  test -x /work/venv/bin/vllm' || die "building the Python environment failed, see the output above."
check_source    # the build must not have changed tracked files
say "INSTALL_DONE. Next: put the weights in $MODEL_DIR and run scripts/calibrate.sh once, then scripts/start.sh"

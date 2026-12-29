#!/usr/bin/env bash
# Is the server running, and is every switch really active?
#
#   scripts/check.sh            (with a key: API_KEY_FILE=/path/to/key scripts/check.sh)
#
# "ok" means the server itself reported it. Some switches print nothing when they work; those are only compared
# with the configuration and listed as "set, not observable". Exit code 0 = no failure.
set -uo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need docker curl python3 git
BAD=0
ok()  { printf 'ok    %s\n' "$*"; }
bad() { printf 'FAIL  %s\n' "$*"; BAD=$((BAD + 1)); }
tmp=$(mktemp -d); trap 'rm -rf -- "$tmp"' EXIT

[ "$(docker container inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = true ] \
  || die "container '$CONTAINER' is not running. Start it with scripts/start.sh"
ok "container is running"
[ "$(docker container inspect -f '{{.Config.Image}}' "$CONTAINER")" = "$IMAGE" ] && ok "image is the tested one" || bad "container runs another image"
if (check_source) 2>"$tmp/src"; then ok "source is the pinned commit plus all patches"; else bad "$(cat "$tmp/src")"; fi

# 1. an answer. The key goes through a file so that it never shows up in the process list.
: > "$tmp/curl"; chmod 600 "$tmp/curl"
if [ -n "${API_KEY_FILE:-}" ]; then printf 'header = "Authorization: Bearer %s"\n' "$(cat "$API_KEY_FILE")" > "$tmp/curl"; fi
if curl -sf --noproxy '*' -K "$tmp/curl" -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
     -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number."}],"max_tokens":2000,"temperature":0}' \
     -o "$tmp/answer" \
   && python3 - "$tmp/answer" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))["choices"][0]["message"]
sys.exit(0 if "42" in (m.get("content") or "") else 1)
PY
then ok "server answers correctly (17 + 25)"; else bad "no answer or a wrong one on port $PORT"; fi

# 2. environment of the container against the configuration
docker container inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER" | grep -E '^(GX_|VLLM_ML5_|VLLM_MISTRAL_|VLLM_DISABLED_KERNELS)' | sort > "$tmp/have"
grep -vE '^[[:space:]]*(#|$)' "$ENV_FILE" | sort > "$tmp/want"
if cmp -s "$tmp/have" "$tmp/want"; then ok "all $(wc -l < "$tmp/want") switches are set as configured"
else bad "switches differ from $ENV_FILE:"; diff "$tmp/want" "$tmp/have" | sed -n 's/^[<>]/      &/p'; fi

# 3. what the server reported at start
docker logs "$CONTAINER" > "$tmp/log" 2>&1
seen()  { if grep -qF -- "$2" "$tmp/log"; then ok "$1"; else bad "$1: message '$2' not found in the log"; fi; }
isset() { grep -q "^$1=" "$tmp/want"; }
isset VLLM_ML5_ONLINE_INT4 && seen "4-bit weights (0001)" "VLLM_ML5_ONLINE_INT4=1 (g32)"
isset VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT && seen "delta layer reading path (0002)" "GDP prefill emits align-mode checkpoints"
if isset GX_KOPF; then seen "short draft head through the output sieve" "GX_KOPF: bereit"
elif isset GX_MTP_DRAFT_VOCAB; then seen "short draft head (0005)" "GX: MTP draft head shortened to $DRAFT_K tokens"
else printf 'off   short draft head (0005): no token list\n'; fi
if isset GX_AUSGABE; then seen "output sieve" "GX_AUSGABE: bereit"
else printf 'off   output sieve: run scripts/calibrate.sh\n'; fi
isset GX_SPEICHER && seen "extra memory (0014)" "GX_SPEICHER belegt"
isset GX_DELTA && seen "lazy Delta state (0014)" "GX_DELTA: bereit"
isset GX_E1 && seen "2-bit scales, first expert table (0015)" "GX_DICHT: E1 Tabelle gepackt"
isset GX_E2 && seen "2-bit scales, second expert table (0015)" "GX_DICHT: E2 Tabelle gepackt"
isset GX_TEXTBAND && seen "text tape (0016)" "gx_textband aktiv"
if isset GX_NULLSPRUNG; then
  # 28 expert layers plus the draft layer
  seen "zero-skipping expert kernel on all 29 tables (0006)" "Tabelle ersetzt und geprueft, ersetzt sind 29"
  if grep -E 'bleibt bei Humming|bleibt fuer diese Schicht aus' "$tmp/log" > "$tmp/left"; then
    bad "zero-skipping kernel refused some layers:"; sort "$tmp/left" | uniq -c | head -5; fi
fi
isset GX_NEBENSTROM && seen "side stream for the experts (0009)" "Routed MoE side stream enabled."
isset GX_ROUTER_LL && seen "router on the small kernel (0013)" "GX_ROUTER_LL: router up to $(sed -n 's/^GX_ROUTER_LL=//p' "$tmp/want") rows on ll_bf16 (True)"
for s in "GX_LESEKOPF:search kernel with 4 heads (0008)" "GX_MTP_NUR_CACHE:draft layer cache only (0010)" \
         "GX_ABKLING_LL:decay table on the small kernel (0013)" "VLLM_ML5_FAST_GDP_DECODE:delta layer writing path (0002)"; do
  isset "${s%%:*}" && printf 'set   %s: not observable from outside\n' "${s#*:}"
done

if [ $BAD = 0 ]; then say "CHECK PASSED"; else say "CHECK FAILED ($BAD)"; exit 1; fi

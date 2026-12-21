#!/usr/bin/env bash
# convert_and_serve.sh: turn the adapter train_lora.py saved into something your server loads, and start it.
#
# Made by Periscope's `lora recipe` (copied as is); your paths are in recipe.env next to this file. Edit that file
# or export a variable to override it. DRY_RUN=1 prints every command without running anything (DRY_RUN must be 0
# or 1: anything else stops the script). SERVER_ARGS, EXL3_EXTRA and PERISCOPE are read with shell quoting.
#
#   ./convert_and_serve.sh qwen4            Qwen4 on llama.cpp: adapter -> adapter.gguf -> fused -> llama-server --lora
#   ./convert_and_serve.sh qwen4-merge      Qwen4, merged instead: merge -> convert_hf_to_gguf -> llama-quantize -> serve
#   ./convert_and_serve.sh glm              GLM: merge -> EXL3 (exllamav3 convert.py) -> your GLM repo's start.sh
#   ./convert_and_serve.sh ROUTE STEP       one step of a route:
#                                             qwen4:       convert | fuse | serve
#                                             qwen4-merge: merge | gguf | quantize | serve
#                                             glm:         merge | exl3 | start
#   ./convert_and_serve.sh show             print the settings this script would use
#
# What was checked where: the commands' flags were read from llama.cpp's and exllamav3's sources and docs and from
# your GLM repo's README and scripts/config.sh (see README.md for each step's label). No step was run on a DGX Spark,
# on Qwen4 35B-A3B or on GLM-5.3-Flash. Nothing here uploads anything.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$HERE/recipe.env" ]]; then
  # shellcheck source=/dev/null
  source "$HERE/recipe.env"
fi

DRY_RUN="${DRY_RUN:-0}"
if [[ ! "$DRY_RUN" =~ ^[01]$ ]]; then
  printf 'error: DRY_RUN must be 0 or 1, not %q (nothing was run)\n' "$DRY_RUN" >&2
  exit 2
fi
PYTHON="${PYTHON:-python3}"
PERISCOPE="${PERISCOPE:-python3 -m periscope.packs}"   # run from Periscope's engine/ folder, or set this
ADAPTER_DIR="${ADAPTER_DIR:-$HERE/adapter}"            # what train_lora.py --out wrote
BASE_HF_DIR="${BASE_HF_DIR:-}"                         # the base's Hugging Face folder (config.json, tokenizer; weights for merges)

# --- Qwen4 on llama.cpp ---------------------------------------------------------------------------------------------
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"      # a llama.cpp checkout (for its convert_*.py scripts)
SERVED_GGUF="${SERVED_GGUF:-}"                         # the GGUF you serve (the first part of a split model)
ADAPTER_GGUF="${ADAPTER_GGUF:-$HERE/adapter.gguf}"
FUSED_GGUF="${FUSED_GGUF:-$HERE/adapter-fused.gguf}"
FUSE="${FUSE:-auto}"          # auto or 1: run `lora fuse` (fuses what SERVED_GGUF stores fused, else copies the adapter); 0: never
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-llama-quantize}"
SERVER_ARGS="${SERVER_ARGS:-}"   # the flags you already serve with (your Spark Swapper card's), shell-quoted, e.g. --ctx-size 262144 --jinja
LORA_SCALE="${LORA_SCALE:-1.0}"
MERGED_DIR="${MERGED_DIR:-$HERE/merged}"
MERGED_DTYPE="${MERGED_DTYPE:-bf16}"
MERGED_GGUF="${MERGED_GGUF:-$HERE/merged-bf16.gguf}"
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"
QUANT_GGUF="${QUANT_GGUF:-$HERE/merged-$QUANT_TYPE.gguf}"

# --- GLM: merged, requantized to EXL3, served by your GLM Spark repo -------------------------------------------------
GLM_REPO="${GLM_REPO:-$HOME/glm-5.3-flash-1210-dgx-spark}"
EXLLAMAV3_DIR="${EXLLAMAV3_DIR:-$HOME/exllamav3}"      # an exllamav3 checkout with its library installed
EXL3_DIR="${EXL3_DIR:-$HERE/exl3}"
EXL3_WORK_DIR="${EXL3_WORK_DIR:-$HERE/exl3-work}"
EXL3_BITS="${EXL3_BITS:-2.5}"
EXL3_HEAD_BITS="${EXL3_HEAD_BITS:-6}"
EXL3_CODEBOOK="${EXL3_CODEBOOK:-mul1}"                 # your GLM repo's 2.5bpw checkpoint is a mul1 one
EXL3_HQ="${EXL3_HQ:-1}"                                # 1: -hq (attention / shared-expert layers at higher bitrates); 0: not
EXL3_EXTRA="${EXL3_EXTRA:-}"                           # more convert.py flags, shell-quoted

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# words NAME: split the variable NAME into the array _w the way the shell reads a command line, so a quoted argument
# with spaces stays one argument. It is your own setting (recipe.env is sourced anyway); globbing is off while it runs.
words() {
  _w=()
  local _src=${!1:-}
  [[ -n "$_src" ]] || return 0
  set -f
  eval "_w=($_src)" || { set +f; die "$1 isn't valid shell words: $_src"; }
  set +f
}

[[ "$EXL3_HQ" =~ ^[01]$ ]] || die "EXL3_HQ must be 0 or 1, not $EXL3_HQ"

# run CMD ARGS...: print the command exactly as a shell would read it, then run it (DRY_RUN=1: print only).
run() {
  printf '+'; printf ' %q' "$@"; printf '\n'
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}

# need NAME DESCRIPTION [file|dir]: the variable must be set (and the path exist), or stop. A dry run only warns.
need() {
  local name=$1 what=$2 kind=${3:-} val=${!1:-}
  local problem=""
  if [[ -z "$val" ]]; then problem="$name is not set ($what): set it in recipe.env or export it"
  elif [[ "$kind" == file && ! -f "$val" ]]; then problem="$name=$val: no such file ($what)"
  elif [[ "$kind" == dir && ! -d "$val" ]]; then problem="$name=$val: no such folder ($what)"
  fi
  if [[ -n "$problem" ]]; then
    if [[ "$DRY_RUN" == 1 ]]; then say "# warning: $problem"; else die "$problem"; fi
  fi
}

periscope() { words PERISCOPE; run "${_w[@]}" "$@"; }

# ===================================================================================================== Qwen4 (llama.cpp)

qwen4_convert() {
  need ADAPTER_DIR "the adapter folder train_lora.py wrote" dir
  need BASE_HF_DIR "the base's Hugging Face folder: convert_lora_to_gguf.py reads its config.json (no weights needed)" dir
  need LLAMA_CPP_DIR "a llama.cpp checkout" dir
  run "$PYTHON" "$LLAMA_CPP_DIR/convert_lora_to_gguf.py" --base "$BASE_HF_DIR" --outtype f16 \
      --outfile "$ADAPTER_GGUF" "$ADAPTER_DIR"
}

qwen4_fuse() {
  need SERVED_GGUF "the GGUF you serve" file
  case $FUSE in
    auto|1)
      # llama.cpp's converter writes LoRAs on projections the served GGUF stores as one fused tensor as separate
      # adapters, which llama.cpp refuses: Qwen4's in_proj_qkv + in_proj_z (attn_qkv_gate), in_proj_b + in_proj_a
      # (ssm_beta_alpha), q/k/v of a GGUF converted with --fuse-qkv (attn_qkv). `lora fuse` reads the served GGUF's
      # header, fuses every such set, checks the result would load on it, and copies the adapter as it is when there
      # is nothing to fuse; so auto always runs it rather than guessing from tensor names here.
      periscope lora fuse "$ADAPTER_GGUF" --base "$SERVED_GGUF" --out "$FUSED_GGUF" || {
        local rc=$?
        die "lora fuse stopped (exit $rc; its own message is above). If Periscope didn't start, set PERISCOPE to how you run it (default: python3 -m periscope.packs, from Periscope's engine/ folder). FUSE=0 skips fusing, but llama-server then refuses the adapter if the served GGUF stores any of its projections fused."
      } ;;
    0)
      say "# FUSE=0: using $ADAPTER_GGUF as it is (llama-server refuses it if the served GGUF stores any of its projections fused)"
      run cp "$ADAPTER_GGUF" "$FUSED_GGUF" ;;
    *) die "FUSE must be auto, 1 or 0, not $FUSE" ;;
  esac
}

qwen4_serve() {
  need SERVED_GGUF "the GGUF you serve" file
  local -a extra=() lora=(--lora "$FUSED_GGUF")
  words SERVER_ARGS; extra=(${_w[@]+"${_w[@]}"})
  # --lora-scaled FILE:SCALE loads it at another strength; GET/POST /lora-adapters reads and changes the scale live.
  if [[ "$LORA_SCALE" != 1 && "$LORA_SCALE" != 1.0 ]]; then lora=(--lora-scaled "$FUSED_GGUF:$LORA_SCALE"); fi
  run "$LLAMA_SERVER" -m "$SERVED_GGUF" "${lora[@]}" ${extra[@]+"${extra[@]}"}
}

qwen4_merge() {
  need BASE_HF_DIR "the base's Hugging Face folder with its safetensors weights" dir
  need ADAPTER_DIR "the adapter folder train_lora.py wrote" dir
  periscope lora merge --base-hf "$BASE_HF_DIR" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR" --dtype "$MERGED_DTYPE"
}

qwen4_gguf() {
  need LLAMA_CPP_DIR "a llama.cpp checkout" dir
  run "$PYTHON" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" --outtype "$MERGED_DTYPE" --outfile "$MERGED_GGUF"
}

qwen4_quantize() {
  run "$LLAMA_QUANTIZE" "$MERGED_GGUF" "$QUANT_GGUF" "$QUANT_TYPE"
}

qwen4_serve_merged() {
  local -a extra=()
  words SERVER_ARGS; extra=(${_w[@]+"${_w[@]}"})
  run "$LLAMA_SERVER" -m "$QUANT_GGUF" ${extra[@]+"${extra[@]}"}
}

# ===================================================================================================== GLM (EXL3)

glm_merge() {
  need BASE_HF_DIR "GLM-5.3-Flash's 16-bit Hugging Face folder (the weights the adapter was trained on)" dir
  need ADAPTER_DIR "the adapter folder train_lora.py wrote" dir
  periscope lora merge --base-hf "$BASE_HF_DIR" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR" --dtype "$MERGED_DTYPE"
}

glm_exl3() {
  need EXLLAMAV3_DIR "an exllamav3 checkout (convert.py runs from its folder)" dir
  need MERGED_DIR "the merged 16-bit checkpoint" dir
  local -a extra=() hq=()
  if [[ "$EXL3_HQ" == 1 ]]; then hq=(-hq); fi
  words EXL3_EXTRA; extra=(${_w[@]+"${_w[@]}"})
  say "# the same command, with Periscope's checks: $PERISCOPE lora exl3-command --merged $MERGED_DIR --out $EXL3_DIR --work $EXL3_WORK_DIR --bits $EXL3_BITS --head-bits $EXL3_HEAD_BITS --codebook $EXL3_CODEBOOK --hq $EXL3_HQ${EXL3_EXTRA:+ (then add: $EXL3_EXTRA)}"
  run "$PYTHON" "$EXLLAMAV3_DIR/convert.py" -i "$MERGED_DIR" -o "$EXL3_DIR" -w "$EXL3_WORK_DIR" \
      -b "$EXL3_BITS" -hb "$EXL3_HEAD_BITS" -cb "$EXL3_CODEBOOK" ${hq[@]+"${hq[@]}"} ${extra[@]+"${extra[@]}"}
}

glm_start() {
  need GLM_REPO "your clone of glm-5.3-flash-1210-dgx-spark" dir
  need EXL3_DIR "the EXL3 checkpoint to serve" dir
  say "+ cd $(printf '%q' "$GLM_REPO") && MODEL_SOURCE=local MODEL_DIR=$(printf '%q' "$EXL3_DIR") DRY_RUN=$DRY_RUN ./start.sh"
  # Your repo's start.sh has its own DRY_RUN=1 (it prints its plan and changes nothing), so a dry run still runs it.
  if [[ -d "$GLM_REPO" ]]; then
    (cd "$GLM_REPO" && MODEL_SOURCE=local MODEL_DIR="$EXL3_DIR" DRY_RUN="$DRY_RUN" ./start.sh)
  fi
}

show() {
  local v
  for v in DRY_RUN PYTHON PERISCOPE ADAPTER_DIR BASE_HF_DIR LLAMA_CPP_DIR SERVED_GGUF ADAPTER_GGUF FUSED_GGUF FUSE \
           LLAMA_SERVER SERVER_ARGS LORA_SCALE MERGED_DIR MERGED_DTYPE MERGED_GGUF QUANT_TYPE QUANT_GGUF \
           GLM_REPO EXLLAMAV3_DIR EXL3_DIR EXL3_WORK_DIR EXL3_BITS EXL3_HEAD_BITS EXL3_CODEBOOK EXL3_HQ EXL3_EXTRA; do
    printf '%-15s %s\n' "$v" "${!v}"
  done
}

route=${1:-}
step=${2:-all}
case "$route:$step" in
  qwen4:all) qwen4_convert; qwen4_fuse; qwen4_serve ;;
  qwen4:convert) qwen4_convert ;;
  qwen4:fuse) qwen4_fuse ;;
  qwen4:serve) qwen4_serve ;;
  qwen4-merge:all) qwen4_merge; qwen4_gguf; qwen4_quantize; qwen4_serve_merged ;;
  qwen4-merge:merge) qwen4_merge ;;
  qwen4-merge:gguf) qwen4_gguf ;;
  qwen4-merge:quantize) qwen4_quantize ;;
  qwen4-merge:serve) qwen4_serve_merged ;;
  glm:all) glm_merge; glm_exl3; glm_start ;;
  glm:merge) glm_merge ;;
  glm:exl3) glm_exl3 ;;
  glm:start) glm_start ;;
  show:*) show ;;
  *) sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; [[ -z "$route" ]] || die "unknown route or step: $route $step"; exit 2 ;;
esac

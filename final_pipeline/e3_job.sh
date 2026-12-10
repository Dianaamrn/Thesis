#!/usr/bin/env bash
# One execution of final_pipeline.ipynb for the experiments of 1 Dec 2026 (E3 CASE2, E4 full).
#   bash final_pipeline/e3_job.sh <name> <copy-settings-from or -> [VAR=value ...]
# <name> is the output folder final_pipeline/output/e3/<name>. If a second folder is given, its first embeddings and
# warm-update epochs (Parts 3-4) are copied first, so this execution trains nothing before its runs (shuffled orders and
# ablations then use exactly the settings chosen on the real order). VAR=value pairs set the NB_* options.
set -u
cd ~/Thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/phase1/.pystow
OUT=$PWD/final_pipeline/output/e3
name=$1; src=$2; shift 2
mkdir -p "$OUT/$name" "$OUT/_notebooks"
if [ "$src" != "-" ]; then
  [ -d "$OUT/$src/update_epochs" ] && cp -rn "$OUT/$src/update_epochs" "$OUT/$name/"
  if ! printf '%s\n' "$@" | grep -q '^NB_EMBEDDER=random$'; then
    [ -d "$OUT/$src/first_embedding" ] && cp -rn "$OUT/$src/first_embedding" "$OUT/$name/"
  fi
fi
echo "$(date -u '+%F %T') start $name $*"
env NB_HELDOUT=0 NB_OUT="$OUT/$name" "$@" jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb \
    --output "$name" --output-dir "$OUT/_notebooks" --ExecutePreprocessor.timeout=-1 > "$OUT/$name/nbconvert.log" 2>&1
rc=$?
n=$(ls "$OUT/$name"/runs/*/summary.json 2>/dev/null | wc -l)
echo "$(date -u '+%F %T') end $name rc=$rc runs=$n"

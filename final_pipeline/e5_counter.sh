#!/usr/bin/env bash
# 7 Dec: counting baseline (NB_SCORER=novelty / novelty_disease) with the 1 Dec design on CASE1, CASE2 and the full data,
# real order and the three random orders. Runs in /dev/shm/${USER}_thesis (the server disk is full).
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e5
one() { name=$1; src=$2; shift 2; o=$E/$name; mkdir -p $o; [ -n "$src" ] && cp -rn $src/update_epochs $o/ 2>/dev/null
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always NB_HELDOUT=0 NB_DIM=16 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E
jobs=()
for sc in novelty novelty_disease; do for ds in case1 case2 full; do
  src=$PWD/final_pipeline/output/case1_d64_real; dim=64   # case1: settings saved for 64 dims only (dims do not matter here)
  [ $ds != case1 ] && dim=16; [ $ds = case2 ] && src=~/Thesis/final_pipeline/output/e3/case2_d16_real; [ $ds = full ] && src=~/Thesis/final_pipeline/output/e3/full_d16_real
  jobs+=("${ds}_${sc}_real|$src|NB_DATASET=$ds NB_SCORER=$sc NB_DIM=$dim")
  for s in 1 2 3; do jobs+=("${ds}_${sc}_s$s|$src|NB_DATASET=$ds NB_SCORER=$sc NB_DIM=$dim NB_SHUFFLE_STREAM=$s"); done
done; done
printf '%s\n' "${jobs[@]}" | xargs -P 6 -I{} bash -c 'IFS="|" read -r n s v <<< "{}"; one "$n" "$s" $v'
echo COUNTER_DONE

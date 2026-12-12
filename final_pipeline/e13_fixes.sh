#!/usr/bin/env bash
# 11 Dec: the four design fixes on the inserted-drift streams of the full data.
#   fix 1 NB_START=stream      first reference = first 1,000 stream triples (same material as the stream)
#   fix 2 NB_ZTEST=cluster     Z with each share's variance from the dates as clusters, window/reference 1,000 triples
#   fix 3 NB_INSERT_SET=known  only triples whose gene and disease are in the starting graph (no new entity: topic only)
#   fix 4 10 stream orders, matched no-change streams (same seeds), random-vector control
# Streams: 3,000 non-cancer triples, then sudden (ramp 0) or gradual (ramp 1000) change, then 1,500 cancer triples;
# 'none' = the same length without cancer. Ablation 'pooled250': fixes 1, 3, 4 with the current test (pooled Z, 250).
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e13; mkdir -p $E/_nb
one() { name=$1; src=$2; shift 2; o=$E/$name; mkdir -p $o/first_embedding; cp -r $src/update_epochs $o/ 2>/dev/null
  case "$*" in *NB_EMBEDDER*) ;; *) cp $src/first_embedding/*state.pkl $o/first_embedding/ 2>/dev/null ;; esac
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_BATCH=20 NB_BASELINE=d80p NB_RULES=R2_always NB_HELDOUT=0 \
  NB_DATASET=full NB_DIM=16 NB_START=stream NB_INSERT_SET=known NB_INSERT_START=3000 NB_INSERT_TAIL=1500 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline_fixes.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E
F=~/Thesis/final_pipeline/output/e3/full_d16_real
j=()
for r in 0 1 2 3 4 5 6 7 8 9; do for ramp in none 0 1000; do
  j+=("fix_${ramp}_r$r|$F|NB_INSERT=$ramp:$r NB_ZTEST=cluster NB_WINDOW=1000")
  j+=("fix_${ramp}_r${r}_randomvec|$F|NB_INSERT=$ramp:$r NB_ZTEST=cluster NB_WINDOW=1000 NB_EMBEDDER=random NB_MODELS=TransE")
  j+=("pooled250_${ramp}_r$r|$F|NB_INSERT=$ramp:$r")
done; done
printf '%s\n' "${j[@]}" | xargs -P 6 -I{} bash -c 'IFS="|" read -r n s v <<< "{}"; sleep $((RANDOM % 20)); one "$n" "$s" $v'
echo E13_DONE

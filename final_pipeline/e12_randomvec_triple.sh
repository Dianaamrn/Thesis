#!/usr/bin/env bash
# 10 Dec: no-change streams, single triples in random order, random vectors in place of the embedding (lower limit of false alarms)
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e12; mkdir -p $E/_nb
one() { name=$1; src=$2; shift 2; o=$E/$name; mkdir -p $o/first_embedding; cp -r $src/update_epochs $o/ 2>/dev/null
  case "$*" in *NB_EMBEDDER*) ;; *) cp $src/first_embedding/*state.pkl $o/first_embedding/ 2>/dev/null ;; esac
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_BATCH=20 NB_BASELINE=d80p NB_INSERT_UNIT=triple NB_RULES=R2_always NB_HELDOUT=0 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline_unit.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E
F=~/Thesis/final_pipeline/output/e3/full_d16_real
j=()
for r in 0 1 2; do j+=("ins_none_r${r}_randomvec|$F|NB_DATASET=full NB_DIM=16 NB_INSERT=none:$r NB_EMBEDDER=random"); done
printf '%s\n' "${j[@]}" | xargs -P 3 -I{} bash -c 'IFS="|" read -r n s v <<< "{}"; one "$n" "$s" $v'
echo E12_DONE

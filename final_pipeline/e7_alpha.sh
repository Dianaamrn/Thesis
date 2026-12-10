#!/usr/bin/env bash
# 8 Dec: date split (d80p) with alpha 0.001 instead of 0.025 (same tests as e6, SVM pipeline), plus a diagnostic:
# the no-change inserted streams with random vectors at alpha 0.025 (do the false alarms after a refit need trained vectors?)
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e7; mkdir -p $E/_nb
one() { name=$1; src=$2; shift 2; o=$E/$name; mkdir -p $o/first_embedding; cp -r $src/update_epochs $o/ 2>/dev/null
  case "$*" in *NB_EMBEDDER*) ;; *) cp $src/first_embedding/*state.pkl $o/first_embedding/ 2>/dev/null ;; esac
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_BATCH=20 NB_BASELINE=d80p NB_RULES=R2_always NB_HELDOUT=0 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E
C1=$PWD/final_pipeline/output/case1_d64_real; C2=~/Thesis/final_pipeline/output/e3/case2_d16_real; F=~/Thesis/final_pipeline/output/e3/full_d16_real
j=()
j+=("full_real|$F|NB_DATASET=full NB_DIM=16 NB_ALPHA=0.001")
for r in 0 1 2; do for ramp in none 0 1000; do j+=("ins_${ramp}_r$r|$F|NB_DATASET=full NB_DIM=16 NB_ALPHA=0.001 NB_INSERT=$ramp:$r"); done; done
for r in 0 1 2; do j+=("ins_none_r${r}_randomvec|$F|NB_DATASET=full NB_DIM=16 NB_INSERT=none:$r NB_EMBEDDER=random"); done
j+=("case1_real|$C1|NB_DATASET=case1 NB_DIM=64 NB_ALPHA=0.001"); for s in 1 2 3; do j+=("case1_s$s|$C1|NB_DATASET=case1 NB_DIM=64 NB_ALPHA=0.001 NB_SHUFFLE_STREAM=$s"); done
j+=("case2_real|$C2|NB_DATASET=case2 NB_DIM=16 NB_ALPHA=0.001"); for s in 1 2 3; do j+=("case2_s$s|$C2|NB_DATASET=case2 NB_DIM=16 NB_ALPHA=0.001 NB_SHUFFLE_STREAM=$s"); done
j+=("full_s1|$F|NB_DATASET=full NB_DIM=16 NB_ALPHA=0.001 NB_SHUFFLE_STREAM=1")
printf '%s\n' "${j[@]}" | xargs -P 6 -I{} bash -c 'IFS="|" read -r n s v <<< "{}"; one "$n" "$s" $v'
echo E7_DONE

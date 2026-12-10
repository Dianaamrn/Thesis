#!/usr/bin/env bash
# 8 Dec: the 1 Dec design with the baseline split by whole dates (NB_BASELINE=d80p) instead of every 5th triple (i80p).
# Same tests as 7 Dec: full data real + random order, inserted drift (none / sudden / gradual 1000), CASE1, CASE2;
# the SVM pipeline (5 models x 2 compositions) and the counting baseline. In /dev/shm (server disk full).
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e6; mkdir -p $E/_nb
one() { name=$1; src=$2; shift 2; o=$E/$name; mkdir -p $o/first_embedding; cp -r $src/update_epochs $o/ 2>/dev/null
  case "$*" in *NB_SCORER*) ;; *) cp $src/first_embedding/*state.pkl $o/first_embedding/ 2>/dev/null ;; esac
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_BATCH=20 NB_BASELINE=d80p NB_RULES=R2_always NB_HELDOUT=0 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E
C1=$PWD/final_pipeline/output/case1_d64_real; C2=~/Thesis/final_pipeline/output/e3/case2_d16_real; F=~/Thesis/final_pipeline/output/e3/full_d16_real
svm=(); cnt=()
svm+=("full_real|$F|NB_DATASET=full NB_DIM=16")
svm+=("full_s1|$F|NB_DATASET=full NB_DIM=16 NB_SHUFFLE_STREAM=1")
for r in 0 1 2; do for ramp in none 0 1000; do svm+=("ins_${ramp}_r$r|$F|NB_DATASET=full NB_DIM=16 NB_INSERT=$ramp:$r"); done; done
svm+=("case1_real|$C1|NB_DATASET=case1 NB_DIM=64"); for s in 1 2 3; do svm+=("case1_s$s|$C1|NB_DATASET=case1 NB_DIM=64 NB_SHUFFLE_STREAM=$s"); done
svm+=("case2_real|$C2|NB_DATASET=case2 NB_DIM=16"); for s in 1 2 3; do svm+=("case2_s$s|$C2|NB_DATASET=case2 NB_DIM=16 NB_SHUFFLE_STREAM=$s"); done
for sc in novelty novelty_disease; do
  for ds in case1 case2 full; do src=$C1; dim=64; [ $ds = case2 ] && { src=$C2; dim=16; }; [ $ds = full ] && { src=$F; dim=16; }
    cnt+=("${ds}_real_$sc|$src|NB_DATASET=$ds NB_DIM=$dim NB_SCORER=$sc")
    for s in 1 2 3; do cnt+=("${ds}_s${s}_$sc|$src|NB_DATASET=$ds NB_DIM=$dim NB_SCORER=$sc NB_SHUFFLE_STREAM=$s"); done; done
  for r in 0 1 2; do for ramp in none 0 1000; do cnt+=("ins_${ramp}_r${r}_$sc|$F|NB_DATASET=full NB_DIM=16 NB_INSERT=$ramp:$r NB_SCORER=$sc"); done; done
done
run() { printf '%s\n' "$@" | xargs -P $P -I{} bash -c 'IFS="|" read -r n s v <<< "{}"; one "$n" "$s" $v'; }
( P=2; run "${cnt[@]}"; echo COUNT_DONE ) &
( P=5; run "${svm[@]}"; echo SVM_DONE ) &
wait; echo E6_DONE

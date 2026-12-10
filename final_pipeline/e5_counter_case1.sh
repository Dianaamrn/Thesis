#!/usr/bin/env bash
# rerun of the CASE1 counting-baseline executions after the equivalence-check fix (7 Dec)
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp OMP_NUM_THREADS=1
E=$PWD/final_pipeline/output_e5; SRC=$PWD/final_pipeline/output/case1_d64_real
one() { name=$1; shift; o=$E/$name; rm -rf $o; mkdir -p $o; cp -r $SRC/update_epochs $o/
  echo "$(date -u +%F' '%T) start $name"; env NB_OUT=$o NB_DATASET=case1 NB_DIM=64 NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always NB_HELDOUT=0 "$@" \
  jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir $E/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1
  rc=$?; echo "$(date -u +%F' '%T) end $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
export -f one; export E SRC
for sc in novelty novelty_disease; do echo "case1_${sc}_real NB_SCORER=$sc"; for s in 1 2 3; do echo "case1_${sc}_s$s NB_SCORER=$sc NB_SHUFFLE_STREAM=$s"; done; done | xargs -P 4 -L 1 bash -c 'one "$@"' _
echo CASE1_DONE

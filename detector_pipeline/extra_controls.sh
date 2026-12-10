#!/usr/bin/env bash
# 4 Dec: (a) random-order and renamed-disease controls for the runs that re-embed at new entities; (b) existing pipeline with the
# hierarchy on CASE2 (warm epochs copied from the run without the hierarchy: with it no entity is new, so Part 4 measures nothing)
cd /dev/shm/${USER}_thesis && source ~/drift/.venv/bin/activate
export PYSTOW_HOME=$PWD/pystow TMPDIR=$PWD/tmp JUPYTER_RUNTIME_DIR=$PWD/tmp
new() { c=$1; h=$2; scen=$3; o=$PWD/detector_pipeline/output/$c; [ $h = 0 ] && o=${o}_nohier; n=$(basename $o); echo "$(date -u +%T) start new $n $scen"; OMP_NUM_THREADS=1 NB_JOBS=2 NB_DATASET=$c NB_OUT=$o NB_HIERARCHY=$h NB_UPDATES=fixed,batch NB_UPDATE_SCEN=$scen jupyter nbconvert --to notebook --execute detector_pipeline/detector_pipeline.ipynb --output extra_$n --output-dir detector_pipeline/executed --ExecutePreprocessor.timeout=-1 > $o/nbconvert_extra.log 2>&1; rc=$?; echo "$(date -u +%T) end new $n rc=$rc runs=$(ls $o/runs/*/summary.json | wc -l)"; }
old() { name=$1; shift; o=$PWD/final_pipeline/output_hierarchy/$name; echo "$(date -u +%T) start old $name"; env OMP_NUM_THREADS=1 NB_DATASET=case2 NB_DATA_DIR=$PWD/data_hierarchy NB_OUT=$o NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always NB_HELDOUT=0 "$@" jupyter nbconvert --to notebook --execute final_pipeline/final_pipeline.ipynb --output $name --output-dir final_pipeline/output_hierarchy/_nb --ExecutePreprocessor.timeout=-1 > $o/nbconvert.log 2>&1; rc=$?; echo "$(date -u +%T) end old $name rc=$rc runs=$(ls $o/runs/*/summary.json 2>/dev/null | wc -l)"; }
H=final_pipeline/output_hierarchy
for x in real s1 s2 s3; do rm -rf $H/case2_d64h_$x/update_epochs; mkdir -p $H/case2_d64h_$x/first_embedding; cp -r ~/Thesis/final_pipeline/output/e3/case2_d64_real/update_epochs $H/case2_d64h_$x/; cp -n $H/case2_d64h_real/first_embedding/* $H/case2_d64h_$x/first_embedding/ 2>/dev/null; done
( new case1 0 triples,kept,renamed; new case1 1 triples ) &
new case2 0 kept,renamed,triples &
new case2 1 triples &
( old case2_d64h_real A=1; for s in 1 2 3; do old case2_d64h_s$s NB_SHUFFLE_STREAM=$s; done ) &
wait; echo EXTRA_DONE

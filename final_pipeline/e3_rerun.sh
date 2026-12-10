#!/usr/bin/env bash
# E3 (2 Dec 2026): the 7 executions of e3_case2.sh that never ran. Their input lines ended with a blank, which
# xargs -L 1 reads as a continued line, so several lines were joined into one command (exit 127).
set -u
J=~/Thesis/final_pipeline/e3_job.sh
BASE="NB_DATASET=case2 NB_BATCH=20 NB_BASELINE=i80p NB_RULES=R2_always NB_DIM=16"
{
  echo "case2_d16_batch1_real case2_d16_real $BASE NB_BATCH=1"
  echo "case2_d16_insample_real case2_d16_real $BASE NB_BASELINE=in_sample"
  echo "case2_d16_never_real case2_d16_real $BASE NB_RULES=R0_never"
  echo "case2_d16_cv5_real case2_d16_real $BASE NB_BASELINE=cv5"
  echo "case2_d16_half_real case2_d16_real $BASE NB_BASELINE=held_out"
  echo "case2_d16_batch1_s1 case2_d16_real $BASE NB_BATCH=1 NB_SHUFFLE_STREAM=1"
  echo "case2_d16_random_s1 case2_d16_real $BASE NB_EMBEDDER=random NB_SHUFFLE_STREAM=1"
} | xargs -P 3 -L 1 bash $J
echo E3_RERUN_DONE

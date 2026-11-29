#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -t 870
.local/round014-venv/bin/python experiments/ROUND-029/cpu_diagnosis.py
.local/round014-venv/bin/python experiments/ROUND-029/autograd_recovery.py

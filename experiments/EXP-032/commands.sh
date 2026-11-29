#!/bin/bash
# Original run commands; use a new Run ID and separate authorization for any future execution.
.local/round014-venv/bin/python experiments/ROUND-030/supervisor.py cpu
CUDA_VISIBLE_DEVICES='' .local/round014-venv/bin/python experiments/ROUND-030/cpu_integration.py
ROUND030_GPU_UUID=GPU-a2cc60c0-2774-a27c-7743-76d6235507f6 .local/round014-venv/bin/python experiments/ROUND-030/supervisor.py gpu
.local/round014-venv/bin/python experiments/ROUND-030/supervisor.py verify

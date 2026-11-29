#!/bin/bash
# Set ROUND031_REVIEW_COMMIT to the exact reviewed result commit before execution.
# Human confirmation at an interactive terminal is required.
CUDA_VISIBLE_DEVICES=GPU-a2cc60c0-2774-a27c-7743-76d6235507f6 ROUND031_REVIEW_COMMIT="${ROUND031_REVIEW_COMMIT:?}" .local/round014-venv/bin/python experiments/ROUND-031/supervisor.py start

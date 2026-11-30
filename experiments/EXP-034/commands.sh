#!/bin/bash
# Set exact reviewed result commit and one currently eligible RTX 4090 UUID.
CUDA_VISIBLE_DEVICES="${ROUND032_GPU_UUID:?}" ROUND032_REVIEW_COMMIT="${ROUND032_REVIEW_COMMIT:?}" .local/round014-venv/bin/python experiments/ROUND-032/supervisor.py evaluate

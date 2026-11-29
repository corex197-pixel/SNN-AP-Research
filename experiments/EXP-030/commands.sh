#!/bin/bash
# Stage A only, never call formal training or validation.
set -eu
.local/round014-venv/bin/python experiments/ROUND-028/supervisor.py cpu
.local/round014-venv/bin/python experiments/ROUND-028/supervisor.py gpu
.local/round014-venv/bin/python experiments/ROUND-028/supervisor.py verify

#!/bin/bash
# Example: downstream RL on drawer-open from the pretrained TimeRewarder checkpoint
# (vision-only model, 20 discrete bins -- the released default).
# Any extra arguments are passed through to run_rl.sh (e.g. seed=2).
set -e
cd "$(dirname "$0")"
bash run_rl.sh drawer-open-v2 "$@"

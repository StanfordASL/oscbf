#!/bin/bash
# short: one run of every kind. all: every run of docker/criterion.txt (sims, then speed).
# eval: score the files already in OUT_DIR.
# relax: extra test of the soft constraints (velocity control, 50 bodies), not in the criterion.
set -euo pipefail
cd "$(dirname "$0")"
sim() { python run_sim.py "$@" 2>&1 | grep -v "processing panda\|merge panda\|relink panda\|build time" ; }
mode="${1:-short}"
groups="all ee joint singularity collision wholebody"
case "$mode" in
short)
  sim dynamic --method torque; sim dynamic --method velocity
  sim multi --method torque
  sim clutter --bodies 20 --seeds 2 --method torque ;;
all|sims)
  for m in torque velocity; do
    sim dynamic --method $m
    # shellcheck disable=SC2086
    sim multi --groups $groups --method $m
    sim multi --groups all --method $m --dt 0.001
    for n in 0 10 20 50; do sim clutter --bodies $n --seeds 10 --method $m; done
  done
  if [ "$mode" = all ]; then python speed.py; fi ;;
speed) python speed.py ;;
eval) ;;
relax)
  for a in --penalty=1e3 --max-iter=300 --hard --ideal; do
    python check_relaxation.py $a 2>&1 | grep '^\[relax'
  done
  exit ;;
*) echo "usage: short | all | sims | speed | eval | relax"; exit 2 ;;
esac
python evaluate.py

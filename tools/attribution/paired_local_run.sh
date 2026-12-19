#!/usr/bin/env bash
# Execute preregistered stages only. Each stage must have a sealed clean parent.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python
GIT="/mnt/c/Program Files/Git/cmd/git.exe"
r=results/paired_local_contrast
case "${1:-}" in
  pretest) stages=(probe fit calibration development);;
  test) stages=(test);;
  *) exit 3;;
esac
for s in "${stages[@]}"; do
  echo "START $s $(date -u +%FT%TZ)"
  "$PY" -B -u -m tools.attribution.paired_local "$s"
  "$PY" -B -m tools.attribution.paired_local_verify "$s"
  "$GIT" -c core.autocrlf=false add -- "$r/$s-"*
  "$GIT" diff --cached --check
  "$GIT" -c 'user.name=Dot (for xinnan369)' -c 'user.email=56459961+xinnan369@users.noreply.github.com' commit -m "TASK-016 seal $s"
done

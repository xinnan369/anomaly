#!/usr/bin/env bash
# The caller supplies the environment; no paths or account are baked in.
set -euo pipefail
mode="$1"
shift
: "${TASK017_PYTHON:?Set to the existing Python executable}"
: "${TASK017_GIT:?Set to the Git executable}"
: "${TASK017_AUTHOR:?Set the Git author name}"
: "${TASK017_EMAIL:?Set the Git author email}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$mode" in
  pretest) stages=(probe fit calibration development) ;;
  test) stages=(test) ;;
  *) exit 3 ;;
esac
r=results/connected_reconstruction
for s in "${stages[@]}"; do
  printf 'START %s %s\n' "$s" "$(date -u +%FT%TZ)"
  "$TASK017_PYTHON" -B -u -m tools.attribution.connected_reconstruction "$s" --git "$TASK017_GIT" "$@"
  "$TASK017_PYTHON" -B -m tools.attribution.connected_reconstruction_verify "$s"
  "$TASK017_GIT" -c core.autocrlf=false add -- "$r/$s-"*
  "$TASK017_GIT" diff --cached --check
  "$TASK017_GIT" -c "user.name=$TASK017_AUTHOR" -c "user.email=$TASK017_EMAIL" commit -m "TASK-017 seal $s"
done

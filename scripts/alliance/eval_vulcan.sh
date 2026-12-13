#!/bin/bash
# Phase 7 system evaluation on an Alliance Vulcan CPU node; the LLMs are served by the Aleph gateway (same cluster).
#   sbatch scripts/alliance/eval_vulcan.sh                 every model in configs/llm.yaml benchmark_models
#   MODELS=qwen4-35b-a3b sbatch scripts/alliance/eval_vulcan.sh     one model
# (from the repo root on Vulcan, after scripts/alliance/setup_venv.sh). The judge is configs/llm.yaml `judge` for every model.
# The API key is read on the node from ~/.aleph_tyk.env (written by Vulcan's PAM at login) and never printed.
# Resumable: rows already in reports/system/runs/<model>/*.jsonl are skipped, so a timed-out job can simply be resubmitted.
#SBATCH --account=aip-hcao3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=perovx-eval
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${REPO:-$HOME/scratch/perovskite}"
type module >/dev/null 2>&1 || { set +u; source /etc/profile; set -u; }   # sbatch from a non-login shell lacks the module function
module load StdEnv/2023 python/3.12
source "${VENV:-$HOME/scratch/perovx-venv}/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1

set +x
source "$HOME/.aleph_tyk.env"
export ALEPH_API_KEY="$TYK_KEY"
unset TYK_KEY

MODELS="${MODELS:-all}"
WORKERS="${WORKERS:-12}"
echo "node $(hostname), $(date -Is), git $(git rev-parse --short HEAD 2>/dev/null || echo n/a), models $MODELS, workers $WORKERS"
perovx llm check --models "$MODELS"
perovx eval run --models "$MODELS" --workers "$WORKERS"
# every explain50 row scored by the configured judge: rows first judged by another model get new judge calls, the rest are cached
perovx eval rescore --online --workers "$WORKERS"
perovx eval report
echo "done $(date -Is)"

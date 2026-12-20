#!/usr/bin/env bash
# Headless demo of the Dynamic Handover Dataset (ICRA 2025).
#  1. dataset_stats.py : integrity check (1000 = 900 ID + 100 OOD motions) and statistics
#  2. r2h_replay.py    : headless R2H replay in the authors' MuJoCo scene with their IK
#  3. trajgen_eval.py  : re-implemented nonparametric trajectory generation, Table I protocol
# Prints "[demo] RESULT: PASS|FAIL"; exit code 0|1.
set -u
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
OUT="${DEMO_OUT:-$(mktemp -d)}"
mkdir -p "${OUT}"
N_REPLAY="${DEMO_REPLAY_MOTIONS:-5}"
SEED="${DEMO_SEED:-0}"
echo "[demo] repository: ${ROOT}  outputs: ${OUT}"

status=0
python3 "${ROOT}/docker/dataset_stats.py" "${ROOT}/data/whole_motions" "${OUT}/dataset_stats.json" || status=1
python3 "${ROOT}/docker/r2h_replay.py" "${ROOT}" "${N_REPLAY}" "${SEED}" "${OUT}/r2h_replay.json" || status=1
python3 "${ROOT}/docker/trajgen_eval.py" "${ROOT}/data/whole_motions" "${SEED}" "${OUT}" || status=1

if [[ ${status} -eq 0 ]]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
fi
exit ${status}

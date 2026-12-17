#!/usr/bin/env bash
set -euo pipefail

# Nsight Compute (ncu) sweep on NVIDIA L4 across K to characterize the empirical ridge.
# Run with sudo privileges for GPU performance counters:
#   bash scripts/profile_l4_ncu.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

NCU_BIN="${NCU_BIN:-/usr/local/cuda/bin/ncu}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results_extras/l4_ncu}"
DIMS="${DIMS:-2}"
DTYPE="${DTYPE:-fp16}"
KS="${KS:-3 15 31 63 127}"

METRICS="\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__bytes.sum,\
lts__t_sector_hit_rate.pct,\
l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
launch__shared_mem_per_block_dynamic"

mkdir -p "${OUT_DIR}"

echo "Using ncu:    ${NCU_BIN}"
echo "Using python: ${PYTHON_BIN}"
echo "Output dir:   ${OUT_DIR}"

for MODE in separate fused; do
  for DIR in fwd fwdbwd; do
    for K in ${KS}; do
      OUT_CSV="${OUT_DIR}/${DIMS}d_${DTYPE}_${MODE}_${DIR}_K${K}.csv"
      echo "=== Profiling mode=${MODE} dir=${DIR} K=${K} ==="
      sudo "${NCU_BIN}" \
        --nvtx \
        --nvtx-include "flash_dw_profile/" \
        --profile-from-start off \
        --kernel-name "regex:dw1d_" \
        --metrics "${METRICS}" \
        --csv \
        --force-overwrite \
        --log-file "${OUT_CSV}" \
        "${PYTHON_BIN}" "${SCRIPT_DIR}/ncu_target.py" \
          --dims "${DIMS}" \
          --dtype "${DTYPE}" \
          --mode "${MODE}" \
          --direction "${DIR}" \
          --k "${K}"
    done
  done
done

echo "Done. Raw Nsight Compute CSVs written to ${OUT_DIR}"

#!/bin/bash
# =============================================================================
# run_case.sh: one case of vllm-disagg-ci-smoke-workflow.yaml's
# vllm-disagg-smoke job on Crusoe. Run it on the Spur login node with a
# checkout of the Crusoe vLLM harness (lcskrishna/vllm, branch csrikris-crusoe)
# and an overlay from build_overlay.sh:
#
#   OVERLAY=<OUT>/overlay IMAGE=<the image the overlay was built in> \
#   VLLM_ROUTER_IMAGE=... MODEL_DIR=<the model's dir or Hugging Face cache dir> \
#   run_case.sh <vllm checkout> '<case command from pipeline-disagg.yaml>'
#
# Like the workflow, it writes aiter_cluster_env.sh next to the harness. That
# file puts the overlay first on PYTHONPATH, checks that AITER and FlyDSL load
# from it, and is the case's CLUSTER_ENV_IN; it sources cluster_crs.sh rather
# than cluster.sh. matrix/crusoe.env supplies the other site settings, and
# anything set in the environment wins. The case is submitted without waiting
# (WAIT=0, since squeue and sacct can hang on Spur): the launcher prints the
# job id and log paths, and the job log ends with the gsm8k verdict.
# =============================================================================
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: OVERLAY=... IMAGE=... MODEL_DIR=... $0 <vllm checkout> '<case command>'" >&2; exit 2; }
: "${OVERLAY:?set OVERLAY}" "${IMAGE:?set IMAGE}" "${MODEL_DIR:?set MODEL_DIR}"
vllm_dir="$(cd "$1" && pwd)"
disagg_dir="${vllm_dir}/.buildkite/amd-disagg"
test -f "${disagg_dir}/cluster_crs.sh"
test -f "${OVERLAY}/aiter/__init__.py"
test -f "${OVERLAY}/flydsl/__init__.py"

sed "s|@OVERLAY@|${OVERLAY}|" > "${disagg_dir}/aiter_cluster_env.sh" <<'SH'
#!/usr/bin/env bash
overlay_root=@OVERLAY@
source "$(dirname "${BASH_SOURCE[0]}")/cluster_crs.sh"
export GPU_ARCHS=gfx950
export PYTHONPATH="${overlay_root}${PYTHONPATH:+:${PYTHONPATH}}"
python3 - "${overlay_root}" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
import aiter
import flydsl

root = Path(sys.argv[1]).resolve()
loaded = Path(aiter.__file__).resolve()
flydsl_loaded = Path(flydsl.__file__).resolve()
print(
    f"[aiter-overlay] loaded {loaded}; "
    f"flydsl={version('flydsl')} at {flydsl_loaded}"
)
if root not in loaded.parents:
    raise SystemExit(f"AITER was not loaded from {root}")
if root not in flydsl_loaded.parents:
    raise SystemExit(f"FlyDSL was not loaded from {root}")
PY
SH
chmod +x "${disagg_dir}/aiter_cluster_env.sh"

cd "${vllm_dir}"
source "${disagg_dir}/matrix/crusoe.env"
export IMAGE MODEL_DIR
export CLUSTER_ENV_IN=/vllm-workspace/.buildkite/amd-disagg/aiter_cluster_env.sh
export ACCURACY_LOG_SAMPLES="${ACCURACY_LOG_SAMPLES:-1}"
export BUILDKITE_COMMIT="${BUILDKITE_COMMIT:-aiter-overlay-$(date +%m%d%H%M%S)}"
[[ -n "${VLLM_ROUTER_IMAGE:-}" ]] && export VLLM_ROUTER_IMAGE
command="${2//WAIT=1/WAIT=0}"
echo "[aiter-crusoe] overlay ${OVERLAY}; ${command}"
bash -c "${command}"

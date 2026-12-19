#!/bin/bash
#SBATCH --job-name=aiter-overlay
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
# =============================================================================
# build_overlay.sh: vllm-disagg-ci-smoke-workflow.yaml's build_aiter_wheel job
# as a Crusoe Spur job. It builds the gfx950 AITER wheel and fetches the FlyDSL
# wheel that matches the image, inside the vLLM image the cases will run, and
# unpacks both into an overlay that the cases put first on PYTHONPATH.
#
#   IMAGE=vllm/vllm-openai-rocm@sha256:... AITER_SRC=<checkout with submodules> \
#   OUT=<dir on the shared mount> sbatch --account=... --partition=... --qos=... \
#       --output=<log> --error=<log> .github/scripts/vllm_disagg_crusoe/build_overlay.sh
#
# OUT gets wheels/ (both wheels and the build log), overlay/ (both unpacked) and
# build-info.txt. The container runs as root, so it builds a copy of the source
# in its own filesystem and writes only to a node-local folder, which it hands
# back to the job's user before OUT gets a copy.
# =============================================================================
set -euo pipefail
: "${IMAGE:?set IMAGE to the vLLM image, pinned to a digest}"
: "${AITER_SRC:?set AITER_SRC to the AITER checkout}" "${OUT:?set OUT}"
MAX_JOBS="${MAX_JOBS:-64}"
aiter_sha="$(git -C "${AITER_SRC}" rev-parse HEAD 2>/dev/null || echo unknown)"
scratch="$(mktemp -d /tmp/aiter-overlay.XXXXXX)"
trap 'rm -rf "${scratch}"' EXIT
echo "[aiter-overlay] $(hostname): AITER ${aiter_sha} in ${IMAGE}"

for attempt in 1 2 3; do
    docker pull -q "${IMAGE}" && break
    [[ ${attempt} == 3 ]] && { echo "[aiter-overlay] could not pull ${IMAGE}" >&2; exit 1; }
    sleep 30
done

docker run --rm --network=host \
    -v "${AITER_SRC}:/src:ro" -v "${scratch}:/out" \
    -e AITER_USE_SYSTEM_TRITON=1 -e GPU_ARCHS=gfx950 -e PREBUILD_KERNELS=0 -e MAX_JOBS="${MAX_JOBS}" \
    -e OUT_OWNER="$(id -u):$(id -g)" \
    --entrypoint /bin/bash "${IMAGE}" -lc '
        set -euo pipefail
        trap "chown -R ${OUT_OWNER} /out" EXIT
        cp -a /src /build
        cd /build
        git config --global --add safe.directory /build
        shopt -s nullglob
        rm -rf dist build aiter_meta ./*.egg-info .aiter-build.log
        python3 -c "from importlib.metadata import version; import flydsl; flydsl_version = version(\"flydsl\"); print(f\"Unmodified runtime dependency: flydsl={flydsl_version} at {flydsl.__file__}\")"
        pip uninstall -y aiter amd-aiter || true
        pip config set global.default-timeout 60
        pip config set global.retries 10
        pip install -r requirements.txt
        pip install --upgrade pandas pyzmq einops numpy==1.26.2
        pip install --upgrade "pybind11>=3.0.1"
        pip install --upgrade "ninja>=1.11.1"
        pip install --upgrade "setuptools_scm[toml]>=6.2" wheel packaging psutil
        pip install tabulate
        flydsl_version="$(python3 -c "from importlib.metadata import version; print(version(\"flydsl\"))")"
        echo "Packaging runtime dependency flydsl==${flydsl_version}"
        python3 -m pip download --no-deps --only-binary=:all: --dest dist "flydsl==${flydsl_version}"
        echo "Prebuilding the gfx950 CKTile A8W8 blockscale module"
        python3 .github/scripts/prebuild_vllm_disagg_cktile.py
        echo "Building AITER wheel for GPU_ARCHS=${GPU_ARCHS}, PREBUILD_KERNELS=${PREBUILD_KERNELS}, MAX_JOBS=${MAX_JOBS}"
        python setup.py bdist_wheel 2>&1 | tee .aiter-build.log
        aiter_wheels=(dist/amd_aiter-*.whl)
        flydsl_wheels=(dist/flydsl-*.whl)
        if (( ${#aiter_wheels[@]} != 1 || ${#flydsl_wheels[@]} != 1 )); then
            echo "Expected one amd_aiter and one flydsl wheel, found: ${aiter_wheels[*]} ${flydsl_wheels[*]}" >&2
            exit 1
        fi
        python3 -c "import sys, zipfile; wheel = sys.argv[1]; archive = zipfile.ZipFile(wheel); names = archive.namelist(); prefix = \"aiter_meta/hsa/\"; arches = {name[len(prefix):].split(\"/\", 1)[0] for name in names if name.startswith(prefix) and \"/\" in name[len(prefix):]}; print(f\"AITER wheel entries: {len(names)}; packaged HSA arches: {sorted(arches)}\"); assert archive.testzip() is None, \"corrupt wheel member\"; assert \"aiter/__init__.py\" in names; assert \"aiter/jit/module_gemm_a8w8_blockscale_cktile.so\" in names, \"missing targeted CKTile prebuild\"; assert any(name.startswith(\"aiter_meta/hsa/gfx950/\") and name.endswith(\".co\") for name in names), \"missing gfx950 code objects\"" "${aiter_wheels[0]}"
        python3 -c "import sys, zipfile; wheel = sys.argv[1]; archive = zipfile.ZipFile(wheel); names = archive.namelist(); print(f\"FlyDSL wheel entries: {len(names)}\"); assert archive.testzip() is None, \"corrupt wheel member\"; assert \"flydsl/__init__.py\" in names, \"missing flydsl package\"" "${flydsl_wheels[0]}"
        mkdir -p /out/wheels /out/overlay
        cp "${aiter_wheels[0]}" "${flydsl_wheels[0]}" .aiter-build.log /out/wheels/
        python3 -m zipfile -e "${aiter_wheels[0]}" /out/overlay
        python3 -m zipfile -e "${flydsl_wheels[0]}" /out/overlay
        test -f /out/overlay/aiter/__init__.py && test -f /out/overlay/flydsl/__init__.py
        python3 -c "from importlib.metadata import version; print(\"vllm=\" + version(\"vllm\"))" > /out/versions.txt
        echo "flydsl=${flydsl_version}" >> /out/versions.txt
    '

mkdir -p "${OUT}"
cp -a "${scratch}/." "${OUT}/"
{
    echo "aiter=${aiter_sha}"
    echo "image=${IMAGE}"
    cat "${OUT}/versions.txt"
    echo "built on $(hostname) in job ${SLURM_JOB_ID:-none}, $(date -u +%FT%TZ)"
} > "${OUT}/build-info.txt"
rm -f "${OUT}/versions.txt"
echo "[aiter-overlay] done: $(du -sh "${OUT}/overlay" | cut -f1) in ${OUT}/overlay"

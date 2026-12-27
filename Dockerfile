# syntax=docker/dockerfile:1.7

# Standalone ERNIE 5.5 Flash Preview image for NVIDIA DGX Spark (GB10, SM121 / ARM64).
# Builds completely from scratch on top of the public vllm/vllm-openai nightly image:
#   - CUDA 13.5.37 SBSA toolchain + cuBLAS 13.10.0.20 (hash-verified debs)
#   - vLLM native extensions (_C_stable_libtorch, _moe_C_stable_libtorch) rebuilt for SM121
#   - NCCL 2.30.7 rebuilt for SM121 with IB send-path fence and switchless ring patches
#   - TileLang 0.1.16 (patched for SM120/SM121 MXFP8/MXFP4 + packed-FP4 SMEM TMA) + DeepSeek TileKernels 2.0.0
#   - dgx-spark-networking (sparknet) v0.9.4 one-shot + Zero-SM DirectMesh RoCEv2 collectives
#   - AOT SM121 zero-spill ERNIE 5.5 CUDA router ops (ernie55_sm121_ops.so)
#   - Patched FlashInfer SM120 sparse MLA decode (num_splits_eff grid launch)
#   - ERNIE 5.5 Flash Preview vLLM Python overlay (overlay/vllm/)

ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf

ARG VLLM_UPSTREAM=https://github.com/local-inference-lab/vllm.git
ARG VLLM_BASE_REV=19f2c20ed4d64ae22bd009ceacadd85e2a81e354
ARG CUTLASS_UPSTREAM=https://github.com/NVIDIA/cutlass.git
ARG CUTLASS_REV=cb4247394dd82148787aed73e5dc7cef33cbf862
ARG NCCL_UPSTREAM=https://github.com/NVIDIA/nccl.git
ARG NCCL_REV=73cf112295c33aee2b895f329f592f2a9b4b0f97
ARG NCCL_VERSION_CODE=23007
ARG TILELANG_UPSTREAM=https://github.com/tile-ai/tilelang.git
ARG TILELANG_REV=640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1
ARG TILELANG_VERSION=0.1.16+snapshot.1e7d47837dc5bf181377bfacafa17f873293ffd0
ARG TILE_KERNELS_UPSTREAM=https://github.com/deepseek-ai/TileKernels.git
ARG TILE_KERNELS_REV=66258df6175d2f630ffecb04c5ab66bff8a2ae6a
ARG TILE_KERNELS_VERSION=2.0.0
ARG SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git
ARG SPARKNET_REV=6838c9b796f3ad38044fdf71eb7baf6b8021b04f
ARG SPARKNET_VERSION=0.9.4

# -----------------------------------------------------------------------------
# Stage 1: Upgrade CUDA toolchain to 13.5.37 SBSA (hash-verified debs)
# -----------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS cuda-13-5

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY requirements/cuda-13-5-sbsa.txt /tmp/cuda-13-5-sbsa.txt

RUN <<'EOF'
set -eux
mkdir -p /tmp/cuda-debs
python3 - <<'PY'
import concurrent.futures
import hashlib
import pathlib
import urllib.request

BASE_URL = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/"
out_dir = pathlib.Path("/tmp/cuda-debs")
entries = []
for raw in pathlib.Path("/tmp/cuda-13-5-sbsa.txt").read_text().splitlines():
    line = raw.split("#", 1)[0].strip()
    if not line:
        continue
    _pkg, fname, size_s, hash_s = line.split()
    assert hash_s.startswith("sha256:")
    entries.append((fname, int(size_s), hash_s.split(":", 1)[1]))

def fetch(item):
    fname, expected_size, expected_sha = item
    dst = out_dir / fname
    url = BASE_URL + fname
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, dst)
            data = dst.read_bytes()
            if len(data) != expected_size:
                raise ValueError(f"{fname}: size {len(data)} != {expected_size}")
            got = hashlib.sha256(data).hexdigest()
            if got != expected_sha:
                raise ValueError(f"{fname}: sha256 {got} != {expected_sha}")
            return fname
        except Exception:
            if attempt == 3:
                raise

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    for done in pool.map(fetch, entries):
        print(f"verified {done}", flush=True)
PY
DEBIAN_FRONTEND=noninteractive dpkg -i /tmp/cuda-debs/*.deb
test -z "$(dpkg --audit)"
rm -rf /tmp/cuda-debs /tmp/cuda-13-5-sbsa.txt
cat <<'WIRE' > /usr/local/sbin/spark-wire-cuda-13-5
#!/bin/sh
set -eux
ln -sfn /usr/local/cuda-13.5 /usr/local/cuda
ln -sfn /usr/local/cuda-13.5 /usr/local/cuda-13
ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda
ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda-13
sed -i "s|^TOP[[:space:]]*=.*|TOP = /usr/local/cuda-13.5|" /usr/local/cuda-13.5/bin/nvcc.profile
cu13_dir=/usr/local/lib/python3.12/dist-packages/nvidia/cu13
cuda_lib=/usr/local/cuda-13.5/targets/sbsa-linux/lib
rm -rf "${cu13_dir}/bin" "${cu13_dir}/nvvm"
ln -s /usr/local/cuda-13.5/bin "${cu13_dir}/bin"
ln -s /usr/local/cuda-13.5/nvvm "${cu13_dir}/nvvm"
for lib in libcublas.so.13 libcublasLt.so.13 libnvblas.so.13 libcudart.so.13 libcudart_static.a libcudadevrt.a libnvJitLink.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.5 libnvptxcompiler_static.a libcurand.so.10; do
  ln -sfn "${cuda_lib}/${lib}" "${cu13_dir}/lib/${lib}"
done
rm -f "${cu13_dir}/lib/libnvrtc-builtins.so.13.0" "${cu13_dir}/lib/libnvrtc-builtins.so.13.2"
ln -sfn /usr/local/cuda-13.5/nvvm/lib64/libnvvm.so.4.0.0 "${cu13_dir}/lib/libnvvm.so.4"
ldconfig
WIRE
chmod 0755 /usr/local/sbin/spark-wire-cuda-13-5
/usr/local/sbin/spark-wire-cuda-13-5
EOF

# -----------------------------------------------------------------------------
# Stage 2a: Rebuild vLLM stable CUDA extensions for SM121 (GB10)
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS vllm-native-builder

ARG VLLM_UPSTREAM
ARG VLLM_BASE_REV
ARG CUTLASS_UPSTREAM
ARG CUTLASS_REV
ARG VLLM_COMPILE_JOBS=8
ARG VLLM_NVCC_THREADS=2

ENV TORCH_CUDA_ARCH_LIST=12.1a \
    VLLM_CUTLASS_SRC_DIR=/workspace/cutlass

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/vllm /workspace/cutlass; \
    git -C /workspace/vllm init; \
    git -C /workspace/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /workspace/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /workspace/vllm checkout FETCH_HEAD; \
    git -C /workspace/cutlass init; \
    git -C /workspace/cutlass remote add origin "${CUTLASS_UPSTREAM}"; \
    git -C /workspace/cutlass fetch --depth 1 origin "${CUTLASS_REV}"; \
    git -C /workspace/cutlass checkout FETCH_HEAD; \
    grep -q '#define CUTLASS_MAJOR 4' /workspace/cutlass/include/cutlass/version.h

RUN set -eu; \
    python_path=$(python3 -c 'import sys; print(":".join(sys.path))'); \
    sed -i -E 's#^([[:space:]]*)include\(cmake/external_projects/[a-z0-9_]+\.cmake\)#\1message(STATUS "spark-ernie55: external project skipped")#' \
      /workspace/vllm/CMakeLists.txt; \
    if grep -n 'include(cmake/external_projects/' /workspace/vllm/CMakeLists.txt; then exit 1; fi; \
    attempt=1; \
    until cmake -S /workspace/vllm -B /tmp/vllm-native -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DVLLM_TARGET_DEVICE=cuda \
      -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
      "-DVLLM_PYTHON_PATH=$python_path" \
      -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
      -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
      -DCMAKE_JOB_POOLS:STRING=compile=${VLLM_COMPILE_JOBS} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DNVCC_THREADS=${VLLM_NVCC_THREADS}; do \
      if [ "$attempt" -ge 5 ]; then exit 1; fi; \
      echo "cmake configure attempt $attempt failed; retrying in 30s"; \
      attempt=$((attempt + 1)); sleep 30; \
    done; \
    cmake --build /tmp/vllm-native -j=${VLLM_COMPILE_JOBS} \
      --target _C_stable_libtorch _moe_C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native --component _moe_C_stable_libtorch; \
    test -f /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so; \
    test -f /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so

# -----------------------------------------------------------------------------
# Stage 2b: Build patched NCCL 2.30.7 for SM121
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS nccl-builder

ARG NCCL_UPSTREAM
ARG NCCL_REV
ARG NCCL_COMPILE_JOBS=8

COPY patches/nccl/ /tmp/patches/nccl/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/nccl; \
    git -C /workspace/nccl init; \
    git -C /workspace/nccl remote add origin "${NCCL_UPSTREAM}"; \
    git -C /workspace/nccl fetch --depth 1 origin "${NCCL_REV}"; \
    git -C /workspace/nccl checkout FETCH_HEAD; \
    for p in /tmp/patches/nccl/*.patch; do git -C /workspace/nccl apply "$p"; done; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    mkdir -p /opt/nccl; \
    cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2; \
    sha256sum /opt/nccl/libnccl.so.2 | cut -d" " -f1 > /opt/nccl/libnccl.so.2.sha256

# -----------------------------------------------------------------------------
# Stage 2c: Build patched TileLang 0.1.15 and DeepSeek TileKernels 2.0.0 wheels
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS tilelang-builder

ARG TILELANG_UPSTREAM
ARG TILELANG_REV
ARG TILE_KERNELS_UPSTREAM
ARG TILE_KERNELS_REV
ARG TILE_KERNELS_VERSION
ARG TILELANG_COMPILE_JOBS=8

COPY patches/tilelang/ /tmp/patches/tilelang/
COPY patches/tile_kernels/ /tmp/patches/tile_kernels/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/tilelang /workspace/tile_kernels; \
    git -C /workspace/tilelang init; \
    git -C /workspace/tilelang remote add origin "${TILELANG_UPSTREAM}"; \
    git -C /workspace/tilelang fetch --depth 1 origin "${TILELANG_REV}"; \
    git -C /workspace/tilelang checkout FETCH_HEAD; \
    git -C /workspace/tilelang submodule update --init --recursive --depth 1 \
      || git -C /workspace/tilelang submodule update --init --recursive; \
    for p in /tmp/patches/tilelang/*.patch; do git -C /workspace/tilelang apply "$p"; done; \
    git -C /workspace/tile_kernels init; \
    git -C /workspace/tile_kernels remote add origin "${TILE_KERNELS_UPSTREAM}"; \
    git -C /workspace/tile_kernels fetch --depth 1 origin "${TILE_KERNELS_REV}"; \
    git -C /workspace/tile_kernels checkout FETCH_HEAD; \
    for p in /tmp/patches/tile_kernels/*.patch; do git -C /workspace/tile_kernels apply "$p"; done

RUN set -eux; \
    z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))'); \
    printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt; \
    export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    CMAKE_BUILD_PARALLEL_LEVEL=${TILELANG_COMPILE_JOBS} \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tilelang; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=${TILE_KERNELS_VERSION} \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tile_kernels; \
    ls /opt/tilelang/tilelang-*.whl /opt/tilelang/tile_kernels-*.whl

# -----------------------------------------------------------------------------
# Stage 2d: Build patched sparknet (dgx-spark-networking v0.9.4, ABI v10 + DirectMesh) wheel
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS sparknet-builder

ARG SPARKNET_UPSTREAM
ARG SPARKNET_REV

COPY patches/sparknet-v0.9.4-multicta.patch /tmp/sparknet-v0.9.4-multicta.patch

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/sparknet; \
    git -C /workspace/sparknet init; \
    git -C /workspace/sparknet remote add origin "${SPARKNET_UPSTREAM}"; \
    git -C /workspace/sparknet fetch --depth 1 origin "${SPARKNET_REV}"; \
    git -C /workspace/sparknet checkout FETCH_HEAD; \
    git -C /workspace/sparknet apply --check /tmp/sparknet-v0.9.4-multicta.patch; \
    git -C /workspace/sparknet apply /tmp/sparknet-v0.9.4-multicta.patch; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet; \
    ls /opt/sparknet/dgx_spark_networking-*.whl

# -----------------------------------------------------------------------------
# Stage 3: Final ERNIE 5.5 Runtime
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS runtime

ARG VLLM_UPSTREAM
ARG VLLM_BASE_REV
ARG VLLM_REV=unrecorded
ARG NCCL_VERSION_CODE
ARG TILELANG_VERSION
ARG TILE_KERNELS_VERSION
ARG SPARKNET_VERSION
ARG B12X_VERSION

ENV VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONPATH=/opt/spark-ernie55/vllm \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-ernie55/native \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce

LABEL org.opencontainers.image.source="https://github.com/lastingchild/spark-ernie55" \
      local.ernie.vllm.base="${VLLM_BASE_REV}" \
      local.ernie.vllm.revision="${VLLM_REV}" \
      local.ernie.cuda.version="13.5.37" \
      local.ernie.tilelang.version="${TILELANG_VERSION}" \
      local.ernie.tile_kernels.version="${TILE_KERNELS_VERSION}" \
      local.ernie.sparknet.version="${SPARKNET_VERSION}"

USER root

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Populate base vLLM source tree + prebuilt base extensions + rebuilt SM121 extensions
RUN set -eux; \
    mkdir -p /opt/spark-ernie55/vllm; \
    git -C /opt/spark-ernie55/vllm init; \
    git -C /opt/spark-ernie55/vllm remote add origin "${VLLM_UPSTREAM}"; \
    git -C /opt/spark-ernie55/vllm fetch --depth 1 origin "${VLLM_BASE_REV}"; \
    git -C /opt/spark-ernie55/vllm checkout FETCH_HEAD; \
    rm -rf /opt/spark-ernie55/vllm/.git; \
    installed=$(python3 -c 'from pathlib import Path; import sys; sys.path = [p for p in sys.path if "/opt/spark-ernie55" not in p]; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ernie55/vllm/vllm/

COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so \
  /opt/spark-ernie55/vllm/vllm/_C_stable_libtorch.abi3.so
COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so \
  /opt/spark-ernie55/vllm/vllm/_moe_C_stable_libtorch.abi3.so

# Install patched SM121 NCCL 2.30.7
COPY --from=nccl-builder /opt/nccl/ /opt/spark-ernie55/nccl/
RUN set -eux; \
    target=/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2; \
    test -f "$target"; \
    install -m 0755 /opt/spark-ernie55/nccl/libnccl.so.2 "$target"; \
    rm /opt/spark-ernie55/nccl/libnccl.so.2

# Install hash-locked CuTe DSL 4.7.1 wheels and re-wire CUDA 13.5 symlinks
COPY requirements/cutlass-dsl-aarch64.txt /tmp/cutlass-dsl-aarch64.txt
RUN set -eux; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall --require-hashes \
      -r /tmp/cutlass-dsl-aarch64.txt; \
    rm -f /tmp/cutlass-dsl-aarch64.txt; \
    /usr/local/sbin/spark-wire-cuda-13-5

# Install patched TileLang, TileKernels, and sparknet wheels
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl /tmp/tilelang-wheels/tile_kernels-*.whl

RUN --mount=type=bind,from=sparknet-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    set -eux; \
    rm -rf /opt/sparknet/roce/*; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl

# Patch FlashInfer SM120 sparse MLA decode launchers (launch num_splits_eff instead of full num_splits,
# and pin online-softmax global_sum FMA order for bit-exact parity with stock CUDA 13.0 cubins)
# and rebuild the prebuilt SM121 JIT-cache .so offline.
COPY patches/flashinfer/ /tmp/patches/flashinfer/
RUN <<'EOF'
set -eux
fi_dir=/usr/local/lib/python3.12/dist-packages/flashinfer
for p in /tmp/patches/flashinfer/*.patch; do
  (cd "$fi_dir" && git apply "$p")
done
mkdir -p /tmp/fi-build /opt/spark-ernie55/flashinfer
CUDA_VISIBLE_DEVICES="" \
FLASHINFER_WORKSPACE_BASE=/tmp/fi-build \
FLASHINFER_CUDA_ARCH_LIST="12.1a" \
TORCH_CUDA_ARCH_LIST="12.1a" \
LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
python3 - <<'PY'
import shutil
from flashinfer.jit.mla import gen_sparse_mla_sm120_module

spec = gen_sparse_mla_sm120_module()
spec.build(verbose=False)
assert spec.jit_library_path.is_file(), f"missing {spec.jit_library_path}"
assert spec.aot_path.parent.is_dir(), f"missing {spec.aot_path.parent}"
shutil.copy2(spec.jit_library_path, spec.aot_path)
print("Installed patched FlashInfer SM120 sparse MLA:", spec.aot_path)
PY
so_path=/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so
chmod 0755 "$so_path"
sha256sum "$so_path" | cut -d" " -f1 > /opt/spark-ernie55/flashinfer/sparse_mla_sm120.so.sha256
rm -rf /tmp/fi-build /tmp/patches/flashinfer
EOF

# Compile AOT SM121 zero-spill native CUDA ops (`ernie55_sm121_ops.so`)
COPY csrc/ /opt/spark-ernie55/csrc/
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/spark-ernie55/csrc/build_ops.py \
      /opt/spark-ernie55/csrc/ernie55_sm121_ops.cu \
      /opt/spark-ernie55/native/ernie55_sm121_ops.so

# Apply ERNIE 5.5 vLLM Python overlay (placed last for fast incremental rebuilds)
COPY overlay/vllm/ /opt/spark-ernie55/vllm/vllm/
COPY overlay/requirements/cuda.txt /opt/spark-ernie55/vllm/requirements/cuda.txt
COPY overlay/deleted.txt /tmp/vllm-deleted.txt
RUN set -eux; \
    while read -r rel; do \
      [ -n "$rel" ] || continue; \
      rm -f "/opt/spark-ernie55/vllm/vllm/$rel"; \
    done < /tmp/vllm-deleted.txt; \
    rm -f /tmp/vllm-deleted.txt

# Prebuild native helpers (io_uring direct_io + sparknet RoCE proxy) and verify runtime
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    TILELANG_VERSION=${TILELANG_VERSION} \
    TILE_KERNELS_VERSION=${TILE_KERNELS_VERSION} \
    SPARKNET_VERSION=${SPARKNET_VERSION} \
    python3 - <<'PY'
import ctypes
import hashlib
import importlib.metadata as metadata
import os
import subprocess
from pathlib import Path

assert metadata.version("nvidia-cutlass-dsl") == "4.7.1"
assert metadata.version("tilelang") == os.environ["TILELANG_VERSION"]
assert metadata.version("tile_kernels") == os.environ["TILE_KERNELS_VERSION"]
assert metadata.version("dgx-spark-networking") == os.environ["SPARKNET_VERSION"]

# Verify CUDA 13.5 toolchain
for tool in ("nvcc", "ptxas"):
    out = subprocess.check_output([f"/usr/local/cuda/bin/{tool}", "--version"], text=True)
    assert "release 13.5, V13.5.37" in out, out
cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.13")
rt_ver = ctypes.c_int()
assert cudart.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) == 0 and rt_ver.value == 13050

# Verify patched NCCL 2.30.7
nccl = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
ver = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(ver)) == 0
assert ver.value == int(os.environ["NCCL_VERSION_CODE"]), ver.value
built_sha = Path("/opt/spark-ernie55/nccl/libnccl.so.2.sha256").read_text().strip()
assert hashlib.sha256(Path(nccl).read_bytes()).hexdigest() == built_sha

# Verify rebuilt SM121 vLLM extensions and patched FlashInfer SM120 sparse MLA .so
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    assert Path(f"/opt/spark-ernie55/vllm/vllm/{name}.abi3.so").read_bytes()[:4] == b"\x7fELF"
fi_so = Path("/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so")
fi_sha = Path("/opt/spark-ernie55/flashinfer/sparse_mla_sm120.so.sha256").read_text().strip()
assert hashlib.sha256(fi_so.read_bytes()).hexdigest() == fi_sha

# Prebuild direct_io io_uring helper and sparknet RoCE proxy
from vllm.model_executor.model_loader.direct_io import _native as direct_native
native_path = getattr(direct_native, "prebuild", direct_native._build)()
assert "liburing.so" in subprocess.check_output(["ldd", str(native_path)], text=True)

from sparknet.oneshot._proxy import load as load_sparknet
from sparknet.integration.vllm import SparknetOneShotAllReduce
abi = load_sparknet().roce_abi_version()
print("sparknet v0.9.4 RoCE proxy ABI:", abi, "adapter:", SparknetOneShotAllReduce.backend_name)
assert abi == 10, f"expected sparknet ABI 10, got {abi}"
from sparknet.oneshot._oneshot_split_tilelang import get_split_launcher  # noqa: F401

import torch
sm121_so = Path("/opt/spark-ernie55/native/ernie55_sm121_ops.so")
assert sm121_so.is_file(), f"missing {sm121_so}"
torch.ops.load_library(str(sm121_so))
for op_name in (
    "split_sigmoid_sum",
    "topk10_routing",
    "fused_split_sigmoid_topk10_routing",
    "mxfp4_markov_greedy_pairs",
    "inv_rope_mxfp8_cast",
    "gated_mxfp8_cast",
    "situ_mxfp8_cast",
    "rmsnorm_mxfp8_cast",
    "vocab_embed_masked_bf16",
    "rmsnorm_fp8_quant_deepgemm",
    "situ_mul_fp8_quant_deepgemm",
    "mhc_post_mean_bf16",
    "roce_stage_v4",
    "roce_copy_sys_to_gpu_v4",
    "roce_add_sys_bf16_v4",
    "prepare_mhc_fn_bf16x2",
    "mhc_sp_fused_post_pre_rmsnorm_fp8",
    "vha_tp2_fp8_inv_rope_quant_noz",
    "sigmoid_mul_fp8_quant_deepgemm",
    "sp_unpack_peer_fp8_dbo",
    "dsa_sparse_mla_extend_bf16",
    "build_moe_w2_window_tiles",
):
    assert hasattr(torch.ops.ernie55_sm121, op_name), f"missing op {op_name}"

# Verify b12x is absent and ERNIE 5.5 model package loads cleanly
import importlib.util
assert importlib.util.find_spec("b12x") is None, "b12x must not be installed"
import vllm.models.ernie5_5  # noqa: F401
print("spark-ernie55 standalone build checks passed")
PY

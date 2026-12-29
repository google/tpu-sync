#!/bin/bash

# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# In-container build of one tpu_sync wheel. Runs inside the ml-build container
# (glibc 2.35, matching the TPU runtime): either through the docker wrapper
# ci/build_wheel.sh, or directly as a GitHub Actions job step whose job
# declares the ml-build image as its container (see .github/workflows/).
# Requires root (installs clang-18 and libstdc++-12 through apt).
#
# One wheel per invocation, selected by BUILD_MODE:
#   BUILD_MODE=jax    tpu_sync_jax
#   BUILD_MODE=torch  tpu_sync_torch
# The wheel lands in <repo root>/dist/, named by WHEEL_VERSION_EXTRAS.
#
# The torch wheel needs no torch_tpu checkout: build.sh resolves the
# torch_tpu module from shims/torch_tpu, which takes the API
# header and the XLA pin from the torch_tpu wheel this script installs, and
# the extension binds torch_tpu's symbols at import to the installed wheel.
# With TORCH_TPU_CHECKOUT set, the torch wheel is built against that
# torch_tpu checkout instead (torch_tpu's own Kokoro job builds this way).
#
# Environment:
#   BUILD_MODE               jax (default) or torch
#   WHEEL_VERSION_EXTRAS     suffix appended to the pyproject.toml base version
#                            (default .dev<UTC timestamp>; set to the empty
#                            string for a release wheel)
#   RAIDEN_TORCH_ABIS        torch releases the torch wheel ships an extension
#                            variant for, space-separated, the first one being
#                            the torch the rest of the wheel is compiled
#                            against (default "2.11.0 2.13.0 2.14.0", staying
#                            at three ABIs to keep the wheel under PyPI's
#                            100 MB per-file limit; "2.11.0" alone builds a
#                            single-ABI wheel)
#   RAIDEN_JAX_ABIS          JAX releases the jax wheel ships an extension
#                            variant for, space-separated, the first one being
#                            the release the base wheel builds against (default:
#                            WHEEL_ABIS in third_party/jax/versions.bzl)
#   RAIDEN_JAX_VERSION       single-version override when RAIDEN_JAX_ABIS is
#                            unset
#   HERMETIC_PYTHON_VERSION  Python minor version for the wheel (default "3.12";
#                            "3.13"/"3.14" builds cp313/cp314)
#   TORCH_TPU_INDEX_URL      pip index the torch_tpu wheel named by
#                            torch_tpu.version is installed from (default:
#                            the torch_tpu virtual registry)
#   TORCH_TPU_CHECKOUT       a torch_tpu source checkout to build the torch
#                            wheel against instead of the installed wheel
#                            (optional)
#   BAZEL_CACHE_DIR          bazel disk/repo cache root (default /cache)
#   BAZEL_OUTPUT_BASE        bazel output base (default <cache>/output_base)
#   EXTRA_BAZEL_FLAGS        extra bazel flags, space-separated (optional)

set -exu -o pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

BUILD_MODE="${BUILD_MODE:-jax}"
if [[ "${BUILD_MODE}" != "torch" && "${BUILD_MODE}" != "jax" ]]; then
  echo "ERROR: BUILD_MODE must be 'torch' or 'jax', got '${BUILD_MODE}'" >&2
  exit 1
fi
# Default only when UNSET: an empty-but-set WHEEL_VERSION_EXTRAS is a release
# wheel with the bare pyproject version.
WHEEL_VERSION_EXTRAS="${WHEEL_VERSION_EXTRAS-.dev$(date -u +%Y%m%d%H%M%S)}"
export WHEEL_VERSION_EXTRAS
export HERMETIC_PYTHON_VERSION="${HERMETIC_PYTHON_VERSION:-3.12}"
PY_TAG="cp${HERMETIC_PYTHON_VERSION//./}"
BASE_VERSION="$(sed -n -E 's/^version = "(.*)"/\1/p' "${REPO_ROOT}/pyproject.toml" | head -1)"
WHEEL_FULL_VERSION="${BASE_VERSION}${WHEEL_VERSION_EXTRAS}"
if [[ "${BUILD_MODE}" == "jax" ]]; then
  # shellcheck source=tools/jax/jax_deps.sh
  source "${REPO_ROOT}/tools/jax/jax_deps.sh"
  if [[ -n "${RAIDEN_JAX_ABIS:-}" ]]; then
    read -r -a JAX_ABIS <<< "${RAIDEN_JAX_ABIS}"
  elif [[ -n "${RAIDEN_JAX_VERSION:-}" ]]; then
    JAX_ABIS=("${RAIDEN_JAX_VERSION}")
  else
    WHEEL_ABIS_RAW="$(raiden_jax_wheel_abis "${REPO_ROOT}")"
    mapfile -t JAX_ABIS <<< "${WHEEL_ABIS_RAW}"
  fi
  if [[ ${#JAX_ABIS[@]} -eq 0 ]]; then
    echo "ERROR: JAX_ABIS must name at least one JAX release" >&2
    exit 1
  fi
  for V in "${JAX_ABIS[@]}"; do
    raiden_jax_validate_version "${REPO_ROOT}" "${V}"
  done
fi
read -r -a TORCH_ABIS <<< "${RAIDEN_TORCH_ABIS:-2.11.0 2.13.0 2.14.0}"
export BAZEL_CACHE_DIR="${BAZEL_CACHE_DIR:-/cache}"
export BAZEL_OUTPUT_BASE="${BAZEL_OUTPUT_BASE:-${BAZEL_CACHE_DIR}/output_base}"
EXTRA_BAZEL_FLAGS="${EXTRA_BAZEL_FLAGS:-}"
export TORCH_TPU_INDEX_URL="${TORCH_TPU_INDEX_URL:-https://us-python.pkg.dev/ml-oss-artifacts-transient/torch-tpu-virtual-registry/simple/}"
echo "WHEEL_VERSION_EXTRAS: ${WHEEL_VERSION_EXTRAS}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq wget gnupg ca-certificates patchelf patch >/dev/null
# Add the LLVM jammy-18 apt repo manually (the container's add-apt-repository is
# broken: python apt_pkg is missing for python3.12) unless the image already
# carries it: apt refuses to read its sources when the same suite is listed
# twice under different keyrings.
if ! grep -rqs 'apt.llvm.org/jammy/ llvm-toolchain-jammy-18' /etc/apt/sources.list /etc/apt/sources.list.d/; then
  wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor -o /usr/share/keyrings/llvm.gpg
  echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/jammy/ llvm-toolchain-jammy-18 main" \
    > /etc/apt/sources.list.d/llvm18.list
fi
apt-get update -qq
# clang ships no standard library of its own: it compiles against the newest
# GCC installation present. The container carries only libstdc++ 11, which
# predates parts of the C++20 library this code uses, so 12 is installed
# alongside it and clang selects it automatically. Its runtime is already the
# one the container ships (libstdc++.so.6.0.30), so nothing new is required at
# load time.
apt-get install -y -qq clang-18 llvm-18 libstdc++-12-dev >/dev/null
# Required by the peregrine module and --config=jax_libcxx
# (@rules_foreign_cc//toolchains:preinstalled_pkgconfig_toolchain).
apt-get install -y -qq libibverbs-dev pkg-config >/dev/null
ln -sf /usr/bin/clang-18 /usr/bin/clang
ln -sf /usr/bin/clang++-18 /usr/bin/clang++
ln -sf /usr/bin/llvm-strip-18 /usr/bin/llvm-strip
# Bazel's auto-configured C++ toolchain takes the compiler from CC and falls
# back to the system gcc without it. build.sh sets CC only for the torch leg, so
# export it here for every leg: upstream XLA is only built with clang, and its
# headers do not all compile under gcc.
export CC=clang-18
export CXX=clang++-18
clang --version | head -1
llvm-strip --version | head -1

if [[ "${BUILD_MODE}" == "torch" ]]; then
  if [[ ${#TORCH_ABIS[@]} -eq 0 ]]; then
    echo "ERROR: RAIDEN_TORCH_ABIS must name at least one torch release" >&2
    exit 1
  fi
  # raiden's _tpu_raiden_torch.so and torch_tpu's per-torch-version glue must
  # resolve the SAME libtorch symbols at runtime, so each extension variant is
  # compiled against the exact torch release it is named for, never a
  # floating specifier (torch 2.13.x, for one, drops symbols the 2.11 glue
  # needs, which shows up as an `undefined symbol` at import).
  echo "Installing torch ${TORCH_ABIS[0]} (primary variant)"
  pip install -q "torch==${TORCH_ABIS[0]}" --index-url https://download.pytorch.org/whl/cpu
  TORCH_SOURCE="$(python3 -c 'import torch,pathlib;print(pathlib.Path(torch.__file__).resolve().parent.parent)')"
  export TORCH_SOURCE
  if [[ -n "${TORCH_TPU_CHECKOUT:-}" ]]; then
    echo "Building against the torch_tpu checkout at ${TORCH_TPU_CHECKOUT}"
    export TORCH_TPU_MODULE_PATH="${TORCH_TPU_CHECKOUT}"
  else
    # The torch_tpu wheel this build pairs with: its torch_tpu/include/ holds
    # the API header and the XLA pin the extension compiles against. Only
    # those files are read at build time, so the wheel's own requirements
    # (torch, libtpu) are not installed.
    TORCH_TPU_VERSION="$(tr -d '\r\n ' < "${REPO_ROOT}/torch_tpu.version")"
    # The torch_tpu registry is read with a Google Cloud identity: pip takes it
    # from a netrc entry holding the environment's access token (written from
    # Python so the token never reaches the shell trace). --no-input turns a
    # missing credential into a failure instead of a prompt.
    if [[ "${TORCH_TPU_INDEX_URL}" == https://*.pkg.dev/* ]]; then
      python3 - <<'PY2'
import os, pathlib, subprocess, sys, urllib.error, urllib.request
token = subprocess.run(["gcloud", "auth", "print-access-token"],
                       capture_output=True, text=True, check=True).stdout.strip()
index = os.environ["TORCH_TPU_INDEX_URL"]
host = index.split("/")[2]
netrc = pathlib.Path.home() / ".netrc"
with netrc.open("a") as f:
  f.write(f"machine {host} login oauth2accesstoken password {token}\n")
netrc.chmod(0o600)
# Confirm the identity can read the index before pip hides a refusal behind
# "no matching distribution".
request = urllib.request.Request(index.rstrip("/") + "/torch-tpu/",
                                 headers={"Authorization": f"Bearer {token}"})
try:
  with urllib.request.urlopen(request) as response:
    status = response.status
except urllib.error.HTTPError as error:
  status = error.code
if status != 200:
  account = subprocess.run(["gcloud", "config", "get-value", "account"],
                           capture_output=True, text=True).stdout.strip()
  sys.exit(f"ERROR: {index} answered HTTP {status} to {account or 'the ambient identity'}; "
           "it needs Artifact Registry read access to that repository.")
print(f"torch_tpu index readable: {index}")
PY2
    fi
    echo "Installing torch_tpu ${TORCH_TPU_VERSION}"
    pip install --no-input --no-deps "torch_tpu==${TORCH_TPU_VERSION}" --index-url "${TORCH_TPU_INDEX_URL}"
    # With torch_tpu installed, `import torch` autoloads the torch_tpu
    # backend, whose runtime dependencies are not installed here; the build
    # only reads the wheel's header and pin.
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
  fi
fi

# Separate per-framework wheels: tpu_sync_torch (no jax deps) vs tpu_sync_jax.
# Pick by BUILD_MODE.
if [[ "${BUILD_MODE}" == "torch" ]]; then
  WHEEL_TARGET="//ci/wheel:raiden_torch_wheel"
  WHEEL_DIST="tpu_sync_torch"
else
  WHEEL_TARGET="//ci/wheel:raiden_jax_wheel"
  WHEEL_DIST="tpu_sync_jax"
fi
# Match ONLY the wheel this build just produced. The output directory is shared
# across builds, so bazel-bin/ci/wheel/ accumulates wheels from earlier runs,
# each with a distinct .dev<timestamp>. A broad "${WHEEL_DIST}-*.whl" glob would
# also match those stale wheels and hand multiple paths to the single-wheel
# patchelf step below (which then fails). WHEEL_VERSION_EXTRAS (.dev<timestamp>)
# is unique per build and appears verbatim in the filename, so scope to it.
WHEEL_GLOB="${WHEEL_DIST}-${WHEEL_FULL_VERSION}-*${PY_TAG}-*.whl"

# Every extension carries a static copy of the runtime (one variant per JAX or
# torch release); with default symbol visibility their export tables alone put
# a wheel over PyPI's 100 MB file limit. Hidden visibility keeps only the
# module entry points exported and shrinks each extension to about a third.
EXTRA_BAZEL_FLAGS+=" --copt=-fvisibility=hidden --cxxopt=-fvisibility-inlines-hidden"
if [[ "${BUILD_MODE}" == "jax" ]]; then
  JAX_BUILD_FLAGS=(
    --skip-pip-install
    --skip-server-binaries
    --repo_env=WHEEL_VERSION_EXTRAS="${WHEEL_VERSION_EXTRAS}"
  )
  BAZEL_OUTPUT_BASE="${BAZEL_OUTPUT_BASE}_jax_${JAX_ABIS[0]}" \
    RAIDEN_JAX_VERSION="${JAX_ABIS[0]}" \
    ./build.sh jax "${JAX_BUILD_FLAGS[@]}" "${WHEEL_TARGET}" ${EXTRA_BAZEL_FLAGS}

  mkdir -p "${REPO_ROOT}/dist"
  cp "${REPO_ROOT}"/bazel-bin/ci/wheel/${WHEEL_GLOB} "${REPO_ROOT}/dist/"
  pip install -q wheel
  WHL="$(ls "${REPO_ROOT}"/dist/${WHEEL_GLOB} | head -1)"
  UNPACK_DIR="$(mktemp -d)"
  trap 'rm -rf "${UNPACK_DIR}"' EXIT
  wheel unpack "${WHL}" -d "${UNPACK_DIR}"
  PKG_DIR="$(ls -d "${UNPACK_DIR}"/*/)"
  EXT_DIR="${PKG_DIR}tpu_sync/frameworks/jax"
  cp -f "${EXT_DIR}/_tpu_raiden_jax.so" \
    "${EXT_DIR}/_tpu_raiden_jax_${JAX_ABIS[0]//./_}.so"

  for V in "${JAX_ABIS[@]:1}"; do
    BAZEL_OUTPUT_BASE="${BAZEL_OUTPUT_BASE}_jax_${V}" \
      RAIDEN_JAX_VERSION="${V}" \
      ./build.sh jax "${JAX_BUILD_FLAGS[@]}" ${EXTRA_BAZEL_FLAGS}
    cp -f "${REPO_ROOT}/tpu_sync/frameworks/jax/_tpu_raiden_jax.so" \
      "${EXT_DIR}/_tpu_raiden_jax_${V//./_}.so"
  done

  python3 "${REPO_ROOT}/ci/pack_jax_wheel.py" "${PKG_DIR}" "${JAX_ABIS[@]}"
  rm -f "${WHL}"
  wheel pack "${PKG_DIR}" -d "${REPO_ROOT}/dist"
  echo "===> Wheel(s) built:"
  ls -lh "${REPO_ROOT}"/dist/${WHEEL_GLOB}
  exit 0
fi

./build.sh "${BUILD_MODE}" "${WHEEL_TARGET}" \
  --repo_env=WHEEL_VERSION_EXTRAS="${WHEEL_VERSION_EXTRAS}" \
  ${EXTRA_BAZEL_FLAGS}

mkdir -p "${REPO_ROOT}/dist"
# bazel-bin is the convenience symlink build.sh leaves in the workspace; it
# points at the output directory of whatever configuration the build used.
cp "${REPO_ROOT}"/bazel-bin/ci/wheel/${WHEEL_GLOB} "${REPO_ROOT}/dist/"

# The bazel-built _tpu_raiden_torch.so does not link libpywrap; the torch
# extension loader (tpu_sync/api/torch/torch_abi.py) requires a NEEDED on
# torch_tpu's per-torch-version glue so the torch_tpu symbols resolve in
# RTLD_LOCAL scope at import. The wheel ships one version-suffixed extension
# per torch release in RAIDEN_TORCH_ABIS (_tpu_raiden_torch_<v>.so);
# torch_abi.load_extension picks the variant matching the installed torch.
torch_suffix() {
  "$1" -c 'import torch, re; v = re.match(r"(\d+)\.(\d+)\.(\d+)", torch.__version__); print(f"{v.group(1)}_{v.group(2)}_{v.group(3)}")'
}
if [[ "${BUILD_MODE}" == "torch" ]]; then
  pip install -q wheel
  WHL="$(ls "${REPO_ROOT}"/dist/${WHEEL_GLOB} | head -1)"
  UNPACK_DIR="$(mktemp -d)"
  wheel unpack "${WHL}" -d "${UNPACK_DIR}"
  PKG_DIR="$(ls -d "${UNPACK_DIR}"/*/)"
  EXT_DIR="${PKG_DIR}tpu_sync/frameworks/torch"

  # Each variant NEEDs the glue of the torch release it was compiled against,
  # which ld.so binds to the library torch_tpu_common_loader preloaded under
  # that soname. build.sh's in-tree copy instead carries a NEEDED on the
  # unversioned source-tree name, which no torch_tpu wheel ships.
  set_glue_needed() {
    if patchelf --print-needed "$1" | grep -qx libpywrap_torch_tpu_common.so; then
      patchelf --remove-needed libpywrap_torch_tpu_common.so "$1"
    fi
    patchelf --add-needed "libpywrap_$2_common.so" "$1"
    echo "wheel variant: $(basename "$1") (NEEDED libpywrap_$2_common.so)"
  }

  # Primary variant: the torch this wheel build compiled against.
  SUFFIX="$(torch_suffix python3)"
  mv "${EXT_DIR}/_tpu_raiden_torch.so" "${EXT_DIR}/_tpu_raiden_torch_${SUFFIX}.so"
  set_glue_needed "${EXT_DIR}/_tpu_raiden_torch_${SUFFIX}.so" "${SUFFIX}"

  # Extra variants: rebuild the extension against each additional torch in an
  # isolated venv (a fresh TORCH_SOURCE path forces the bazel torch repo to
  # re-resolve; an in-place pip swap at the same path would be reused stale).
  # Stage venvs under BAZEL_CACHE_DIR rather than /tmp: torch_local_repo.bzl
  # populates @local_torch with `cp -as` symlinks into TORCH_SOURCE, and
  # Bazel's linux-sandbox mounts a private per-action /tmp that hides /tmp
  # symlink targets from compile actions.
  # TODO: Copy only torch/include (and check rctx.execute return codes) in
  # torch_local_repo.bzl so @local_torch does not rely on TORCH_SOURCE
  # symlinks.
  for V in "${TORCH_ABIS[@]:1}"; do
    TORCH_ABI_VENV="${BAZEL_CACHE_DIR}/torch-abi-${V}"
    rm -rf "${TORCH_ABI_VENV}"
    python3 -m venv "${TORCH_ABI_VENV}"
    "${TORCH_ABI_VENV}/bin/pip" install -q "torch==${V}" \
      --index-url https://download.pytorch.org/whl/cpu
    TORCH_SOURCE="$("${TORCH_ABI_VENV}/bin/python3" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent.parent)')"
    export TORCH_SOURCE
    SUFFIX="$(torch_suffix "${TORCH_ABI_VENV}/bin/python3")"
    ./build.sh torch ${EXTRA_BAZEL_FLAGS}
    cp "${REPO_ROOT}/tpu_sync/frameworks/torch/_tpu_raiden_torch.so" \
      "${EXT_DIR}/_tpu_raiden_torch_${SUFFIX}.so"
    set_glue_needed "${EXT_DIR}/_tpu_raiden_torch_${SUFFIX}.so" "${SUFFIX}"
    rm -rf "${TORCH_ABI_VENV}"
  done

  # Strip symbol tables (.symtab/.strtab) from the bundled standalone server
  # binaries so they match the stripped extensions and save ~29 MB in the wheel.
  python3 "${REPO_ROOT}/ci/strip_wheel_binaries.py" "${PKG_DIR}" \
    --strip-tool /usr/bin/llvm-strip-18
  rm -f "${WHL}"
  wheel pack "${PKG_DIR}" -d "${REPO_ROOT}/dist"
fi

echo "===> Wheel(s) built:"
ls -lh "${REPO_ROOT}"/dist/${WHEEL_GLOB}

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
#
# Shared Bazel bootstrap, target lists, and post-build source-tree staging
# helpers for build.sh, ci/run_unit_tests.sh, and tools/run_cc_tests.sh.
# Source this file; do not run it directly.

# Maps a host CPU architecture (defaulting to `uname -m` on Linux) to Bazel's
# Linux release binary arch suffix.
# shellcheck disable=SC2120
raiden_bazel_release_arch() {
  local arch
  if [[ $# -eq 0 ]]; then
    local os
    os="$(uname -s)"
    if [[ "${os}" != "Linux" ]]; then
      echo "ERROR: Unsupported host OS '${os}' for Bazel bootstrap (Linux required)." >&2
      return 1
    fi
    arch="$(uname -m)"
  else
    arch="$1"
  fi
  case "${arch}" in
    x86_64) echo "linux-x86_64" ;;
    aarch64|arm64) echo "linux-arm64" ;;
    *)
      echo "ERROR: Unsupported host architecture '${arch}' for Bazel bootstrap." >&2
      return 1
      ;;
  esac
}

# Prints the host-arch-scoped path to the standalone bootstrap Bazel binary.
raiden_bazel_bootstrap_path() {
  local version="${1:-}"
  if [[ -z "${version}" ]]; then
    echo "ERROR: raiden_bazel_bootstrap_path requires a non-empty Bazel version." >&2
    return 1
  fi
  local bazel_arch
  # shellcheck disable=SC2119
  bazel_arch="$(raiden_bazel_release_arch)" || return 1
  echo "/tmp/bazel-bootstrap-${version}-${bazel_arch}"
}

# Ensures the standalone Bazel binary for <version> and the host architecture
# exists and is executable, downloading it atomically if missing. Prints the
# binary path to stdout.
raiden_ensure_bazel() {
  local version="${1:-}"
  if [[ -z "${version}" ]]; then
    echo "ERROR: raiden_ensure_bazel requires a non-empty Bazel version." >&2
    return 1
  fi
  local bazel_arch bazel_bin url tmp_bin
  # shellcheck disable=SC2119
  bazel_arch="$(raiden_bazel_release_arch)" || return 1
  bazel_bin="/tmp/bazel-bootstrap-${version}-${bazel_arch}"
  if [[ ! -x "${bazel_bin}" ]]; then
    url="https://storage.googleapis.com/bazel/${version}/release/bazel-${version}-${bazel_arch}"
    echo "Bootstrapping standalone Bazel ${version} (${bazel_arch}) to ${bazel_bin}..." >&2
    tmp_bin="$(mktemp "${bazel_bin}.XXXXXX")" || return 1
    if command -v curl > /dev/null; then
      curl -fsSL -o "${tmp_bin}" "${url}" || { rm -f "${tmp_bin}"; return 1; }
    elif command -v wget > /dev/null; then
      wget -qO "${tmp_bin}" "${url}" || { rm -f "${tmp_bin}"; return 1; }
    elif command -v python3 > /dev/null; then
      python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "${url}" "${tmp_bin}" || { rm -f "${tmp_bin}"; return 1; }
    else
      rm -f "${tmp_bin}"
      echo "ERROR: No download tool found (curl, wget, python3) for Bazel bootstrap." >&2
      return 1
    fi
    chmod 0755 "${tmp_bin}" || { rm -f "${tmp_bin}"; return 1; }
    mv -f "${tmp_bin}" "${bazel_bin}" || { rm -f "${tmp_bin}"; return 1; }
  fi
  echo "${bazel_bin}"
}

RAIDEN_PROTO_BAZEL_TARGETS=(
  "//tpu_sync/rpc:raiden_service_py_pb2"
  "//tpu_sync/rpc:coordination_py_pb2"
  "//tpu_sync/proto:control_pipe_py_pb2"
  "//tpu_sync/proto:control_pipe_py_pb2_grpc"
  "//tpu_sync/rpc:coordination_py_pb2_grpc"
  "//tpu_sync/rpc:controller_service_py_pb2"
)

# C++ control-plane service binaries. These do not depend on JAX or Torch.
RAIDEN_SERVER_BAZEL_TARGETS=(
  "//tpu_sync/kv_cache_offload/global_registry:global_registry_server"
  "//tpu_sync/store_node:kv_cache_host_store_node_main"
)

# mooncake_provider is mounted as a submodule inside _tpu_raiden_jax, and
# standalone FFI C++ extensions are omitted under --define raiden_wheel_build=true.
RAIDEN_JAX_EXTENSION_BAZEL_TARGETS=(
  "//tpu_sync/frameworks/jax:_tpu_raiden_jax"
)

RAIDEN_JAX_E2E_BAZEL_TARGETS=(
  "${RAIDEN_PROTO_BAZEL_TARGETS[@]}"
  "${RAIDEN_SERVER_BAZEL_TARGETS[@]}"
  "${RAIDEN_JAX_EXTENSION_BAZEL_TARGETS[@]}"
)

# Copies generated protobuf Python modules from bazel-bin into the source tree.
raiden_stage_proto_artifacts() {
  local workspace_dir="$1"
  echo "=== Copying generated protobuf Python modules ==="
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/rpc/raiden_service_pb2.py" "${workspace_dir}/tpu_sync/rpc/" 2>/dev/null || true
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/rpc/coordination_pb2.py" "${workspace_dir}/tpu_sync/rpc/" 2>/dev/null || true
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/rpc/coordination_pb2_grpc.py" "${workspace_dir}/tpu_sync/rpc/" 2>/dev/null || true
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/rpc/controller_service_pb2.py" "${workspace_dir}/tpu_sync/rpc/" 2>/dev/null || true
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/proto/control_pipe_pb2.py" "${workspace_dir}/tpu_sync/proto/" 2>/dev/null || true
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/proto/control_pipe_pb2_grpc.py" "${workspace_dir}/tpu_sync/proto/" 2>/dev/null || true
}

# Symlinks C++ control-plane service binaries from bazel-bin into the source
# tree. KVCacheStore tests (kv_cache_store_test.py / kv_cache_store_e2e_test.py)
# launch these binaries from their source-tree path, but Bazel emits them under
# bazel-bin/. Symlink them so a fresh checkout can run the tests without extra
# steps.
raiden_stage_server_binaries() {
  local workspace_dir="$1"
  echo "=== Linking C++ control-plane service binaries into source tree ==="
  local rel src dst
  for rel in \
    "tpu_sync/kv_cache_offload/global_registry/global_registry_server" \
    "tpu_sync/store_node/kv_cache_host_store_node_main"; do
    src="${workspace_dir}/bazel-bin/${rel}"
    dst="${workspace_dir}/${rel}"
    if [[ -e "${src}" ]]; then
      ln -sf "${src}" "${dst}"
    fi
  done
}

# Copies compiled JAX shared libraries from bazel-bin into the source tree.
raiden_stage_jax_artifacts() {
  local workspace_dir="$1"
  echo "Copying JAX artifacts..."
  # Remove stale standalone .so files from earlier builds so existing checkouts
  # do not pick up outdated extensions.
  rm -f \
    "${workspace_dir}/tpu_sync/frameworks/jax/_weight_synchronizer_ffi.so" \
    "${workspace_dir}/tpu_sync/frameworks/jax/_kv_cache_manager_ffi.so" \
    "${workspace_dir}/tpu_sync/solutions/mooncake/jax/_mooncake_provider.so"
  cp -f "${workspace_dir}/bazel-bin/tpu_sync/frameworks/jax/_tpu_raiden_jax.so" "${workspace_dir}/tpu_sync/frameworks/jax/"
  # bazel-bin outputs are 0555 read-only; make writable so subsequent builds can overwrite.
  chmod u+w "${workspace_dir}/tpu_sync/frameworks/jax/_tpu_raiden_jax.so"
}

# Stages all artifacts produced by a full JAX build (protos, server binaries,
# and JAX shared libraries) into the source tree.
raiden_stage_jax_e2e_artifacts() {
  local workspace_dir="$1"
  raiden_stage_proto_artifacts "${workspace_dir}"
  raiden_stage_server_binaries "${workspace_dir}"
  raiden_stage_jax_artifacts "${workspace_dir}"
}

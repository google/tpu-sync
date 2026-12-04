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

load("@rules_cc//cc:defs.bzl", "cc_binary")
load("@rules_python//python:defs.bzl", "py_binary")

package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "h2h_benchmark_runner",
    srcs = ["h2h_benchmark_runner.cc"],
    deps = [
        "//tpu_sync/common:net_util",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/kv_cache:kv_cache_manager_base",
        "//tpu_sync/kv_cache:logical_block_manager",
        "//tpu_sync/transport:peer_endpoint",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:initialize",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

py_binary(
    name = "jax_d2d_read_benchmark_runner",
    srcs = ["jax_d2d_read_benchmark_runner.py"],
    type_checking = True,
    deps = [
        "@com_google_absl_py//absl:app",
        "@com_google_absl_py//absl/flags",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_binary(
    name = "jax_pathways_mcjax_weight_sync_benchmark_runner",
    srcs = ["jax_pathways_mcjax_weight_sync_benchmark_runner.py"],
    type_checking = True,
    deps = [
        "//tpu_sync/api/jax:weight_synchronizer_jax_py",
        "//tpu_sync/frameworks/jax:jax_test_utils",
        "//tpu_sync/frameworks/jax:weight_synchronizer_ffi_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl:app",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@jax//jax",
        "@jax//jax/experimental:mesh_utils",
        "@pypi//numpy",
    ],
)

py_binary(
    name = "torch_d2d_read_benchmark_runner",
    srcs = ["torch_d2d_read_benchmark_runner.py"],
    type_checking = True,
    deps = [
        "//tpu_sync/api/torch:kv_cache_manager_torch_py",
        "//tpu_sync/api/torch:torch_tpu_common_loader",
        "//tpu_sync/rpc:coordination_helper",
        "@com_google_absl_py//absl:app",
        "@com_google_absl_py//absl/flags",
        "@pypi//numpy",
        "@torch_tpu//shims/torch",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

py_binary(
    name = "torch_weight_sync_benchmark_runner",
    srcs = ["torch_weight_sync_benchmark_runner.py"],
    type_checking = True,
    deps = [
        "//tpu_sync/api/torch:weight_synchronizer_torch_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl:app",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@pypi//numpy",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

py_binary(
    name = "torch_dist_weight_sync_benchmark_runner",
    srcs = ["torch_dist_weight_sync_benchmark_runner.py"],
    type_checking = True,
    deps = [
        "//tpu_sync/api/torch:torch_tpu_common_loader",
        "//tpu_sync/api/torch:weight_synchronizer_torch_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl:app",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@pypi//numpy",
        "@torch_tpu//shims/torch",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

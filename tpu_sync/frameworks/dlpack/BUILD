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

load("@nanobind_bazel//:build_defs.bzl", "nanobind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "device_memory_buffer",
    srcs = ["device_memory_buffer.cc"],
    hdrs = ["device_memory_buffer.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:pjrt_client",
    ],
)

# Needs a GPU: run with --config=cuda. It is manual so that builds without the
# CUDA config do not pick it up.
cc_test(
    name = "device_memory_buffer_gpu_test",
    srcs = ["device_memory_buffer_gpu_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    tags = [
        "manual",
        "no_oss",
        "notap",
        "requires-gpu-sm80-only",
    ],
    deps = [
        ":device_memory_buffer",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/c_api_client:pjrt_c_api_client",
        "@xla//xla/pjrt/plugin:plugin_names",
        "@xla//xla/pjrt/plugin/xla_gpu:gpu_static_registration",  # buildcleaner: keep
    ],
)

# Raiden's mapping from a DLPack device to a PJRT memory space.
cc_library(
    name = "dlpack_device",
    srcs = ["dlpack_device.cc"],
    hdrs = ["dlpack_device.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/core:xla_compat",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@dlpack",
        "@tsl//tsl/platform:fingerprint",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt:pjrt_compiler",
    ],
)

# Needs a GPU: run with --config=cuda.
cc_test(
    name = "dlpack_device_gpu_test",
    srcs = ["dlpack_device_gpu_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    tags = [
        "manual",
        "no_oss",
        "notap",
        "requires-gpu-sm80-only",
    ],
    deps = [
        ":dlpack_device",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@dlpack",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/c_api_client:pjrt_c_api_client",
        "@xla//xla/pjrt/plugin:plugin_names",
        "@xla//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/pjrt/plugin/xla_gpu:gpu_static_registration",  # buildcleaner: keep
    ],
)

cc_library(
    name = "dlpack_buffer",
    srcs = ["dlpack_buffer.cc"],
    hdrs = ["dlpack_buffer.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":device_memory_buffer",
        ":dlpack_device",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@dlpack",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/python:dlpack_types",
    ],
)

# Needs a GPU: run with --config=cuda. It is manual so that builds without the
# CUDA config do not pick it up.
cc_test(
    name = "dlpack_buffer_gpu_test",
    srcs = ["dlpack_buffer_gpu_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    tags = [
        "manual",
        "no_oss",
        "notap",
        "requires-gpu-sm80-only",
    ],
    deps = [
        ":dlpack_buffer",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@dlpack",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt/c_api_client:pjrt_c_api_client",
        "@xla//xla/pjrt/plugin:plugin_names",
        "@xla//xla/pjrt/plugin/xla_gpu:gpu_static_registration",  # buildcleaner: keep
    ],
)

# Links neither a machine learning framework nor a PJRT plugin.
nanobind_extension(
    name = "_tpu_raiden_dlpack",
    srcs = ["tpu_raiden_dlpack_module.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":device_memory_buffer",
        ":dlpack_buffer",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@dlpack",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
        "@xla//xla/pjrt:pjrt_api",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt/c_api_client:pjrt_c_api_client",
    ],
)

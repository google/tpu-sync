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
load("@rules_python//python:defs.bzl", "py_test")
load("//tpu_sync/core:header_only_cc_info.bzl", "header_only_cc_info")

package(default_visibility = ["//visibility:public"])

config_setting(
    name = "wheel_build",
    values = {"define": "raiden_wheel_build=true"},
)

# Wrapper for the torch_tpu buffer API. The external wheel build (build.sh,
# which passes --define raiden_wheel_build=true) compiles against it without
# linking its objects and binds the symbols at import to the installed
# torch_tpu wheel; every other build links it like a normal dependency.
header_only_cc_info(
    name = "torch_tpu_tensor_buffer_headers",
    header_only = select({
        ":wheel_build": True,
        "//conditions:default": False,
    }),
    deps = [
        "@torch_tpu//csrc/api:tensor_buffer",
    ],
)

_X86_MARCH_COPTS = select({
    "@platforms//cpu:x86_64": ["-march=x86-64-v2"],
    "//conditions:default": [],
})

cc_library(
    name = "weight_synchronizer_torch",
    srcs = ["weight_synchronizer.cc"],
    hdrs = ["weight_synchronizer.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    linkopts = ["-Wl,--allow-shlib-undefined"],
    visibility = ["//visibility:public"],
    deps = [
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        ":torch_tpu_utils",
        ":torch_utils",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@torch_tpu//shims/torch:aten_headers",
        "@xla//xla:future",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
    ],
)

# Removed _weight_synchronizer (consolidated into _tpu_raiden_torch)

cc_library(
    name = "torch_tpu_utils",
    srcs = ["torch_tpu_utils.cc"],
    hdrs = ["torch_tpu_utils.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        "@torch_tpu//shims/torch/torch/headeronly:torch_headeronly",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:layout_utils",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:xla_compat",
        "//tpu_sync/core:xla_raw_transfer_headers",
    ],
)

cc_library(
    name = "torch_utils",
    srcs = ["torch_utils.cc"],
    hdrs = ["torch_utils.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    deps = [
        ":torch_tpu_utils",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:xla_raw_transfer_headers",
    ],
)

cc_library(
    name = "torch_nanobind_utils",
    hdrs = ["torch_nanobind_utils.h"],
    copts = [
        "-fexceptions",
    ],
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@nanobind",
        "@pybind11",  # buildcleaner: keep
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
    ],
)

cc_library(
    name = "pool_layout_nanobind",
    hdrs = ["pool_layout_nanobind.h"],
    copts = [
        "-fexceptions",
    ],
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//tpu_sync/kv_cache:pool_layout",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@nanobind",
    ],
)

cc_library(
    name = "transfer_details_nanobind",
    hdrs = ["transfer_details_nanobind.h"],
    copts = [
        "-fexceptions",
    ],
    features = [
        "-use_header_modules",
    ],
    deps = [
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "@nanobind",
    ],
)

nanobind_extension(
    name = "_transfer_details_nanobind_test_ext",
    testonly = True,
    srcs = ["transfer_details_nanobind_test_ext.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    deps = [
        ":transfer_details_nanobind",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "@nanobind",
    ],
)

py_test(
    name = "transfer_details_nanobind_test",
    srcs = ["transfer_details_nanobind_test.py"],
    deps = [
        ":_transfer_details_nanobind_test_ext",
        "//tpu_sync/api/torch:kv_cache_manager_host_py",
    ],
)

cc_library(
    name = "kv_cache_manager_torch",
    srcs = ["kv_cache_manager.cc"],
    hdrs = ["kv_cache_manager.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    linkopts = ["-Wl,--allow-shlib-undefined"],
    visibility = ["//visibility:public"],
    deps = [
        ":torch_utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@torch_tpu//shims/torch:aten_headers",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:buffer_utils",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/core:kv_manager_holder",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/core:utils",
        "//tpu_sync/core:xla_raw_transfer_headers",
        "//tpu_sync/core/controller:controller_client",
        "//tpu_sync/core/controller:worker_service_server",
        "//tpu_sync/kv_cache:kv_cache_listener",
        "//tpu_sync/transport:block_transport",
        "//tpu_sync/transport:peer_endpoint",
    ],
)

nanobind_extension(
    name = "_tpu_raiden_torch",
    srcs = ["tpu_raiden_torch_module.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    linkopts = ["-Wl,--allow-shlib-undefined"],
    visibility = ["//visibility:public"],
    deps = [
        ":kv_cache_manager_torch",
        ":pool_layout_nanobind",
        ":torch_nanobind_utils",
        ":torch_raw_transfer_bindings",
        ":transfer_details_nanobind",
        ":weight_synchronizer_torch",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/fault_injection:fault_injection_bindings",
        "//tpu_sync/kv_cache:kv_cache_manager_base",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/kv_cache/reshard:reshard_client",
        "//tpu_sync/kv_cache_offload:kv_cache_store",
        "//tpu_sync/kv_cache_offload:kv_cache_store_backend_factory",
        "//tpu_sync/kv_cache_offload:kv_cache_store_wrapper",
        "//tpu_sync/kv_cache_offload/backends:backend",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/solutions/mooncake:mooncake_provider",
        "//tpu_sync/solutions/mooncake/torch:mooncake_provider_bindings",
        "//tpu_sync/telemetry/python:telemetry_binding",
        "//tpu_sync/transport:peer_endpoint",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@torch_tpu//shims/torch:aten_headers",
        "@xla//xla:future",
        "@xla//xla/pjrt:status_casters",
    ],
)

nanobind_extension(
    name = "_tpu_raiden_host",
    srcs = ["tpu_raiden_host_module.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":pool_layout_nanobind",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/kv_cache:kv_cache_manager_base",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/transport:block_transport",
        "//tpu_sync/transport:peer_endpoint",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
    ],
)

cc_library(
    name = "torch_raw_transfer_torch",
    srcs = ["torch_raw_transfer.cc"],
    hdrs = ["torch_raw_transfer.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":torch_tpu_utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch/c10/core:base_headers",
        "@torch_tpu//shims/torch/torch/headeronly:torch_headeronly",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:host_memory_allocator",
        "//tpu_sync/core:raw_dma_pacer",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:utils",
        "//tpu_sync/core:xla_raw_transfer_headers",
    ],
    alwayslink = 1,
)

cc_library(
    name = "torch_raw_transfer_bindings",
    srcs = ["torch_raw_transfer_bindings.cc"],
    hdrs = ["torch_raw_transfer_bindings.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":torch_nanobind_utils",
        ":torch_raw_transfer_torch",
        "//tpu_sync/core:raw_dma_pacer",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nanobind",
        "@torch_tpu//shims/torch:aten_headers",
    ],
    alwayslink = 1,
)

nanobind_extension(
    name = "_torch_raw_transfer",
    srcs = ["torch_raw_transfer_module.cc"],
    features = ["-use_header_modules"],
    linkopts = ["-Wl,--allow-shlib-undefined"],
    tags = ["nobuilder"],
    visibility = ["//visibility:public"],
    deps = [
        ":torch_raw_transfer_bindings",
    ],
)

cc_library(
    name = "torch_raw_transfer_torch_mock",
    srcs = ["torch_raw_transfer.cc"],
    hdrs = ["torch_raw_transfer.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":torch_tpu_utils_mock",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch/c10/core:base_headers",
        "@torch_tpu//shims/torch/torch/headeronly:torch_headeronly",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:host_memory_allocator",
        "//tpu_sync/core:raw_dma_pacer",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:utils",
        "//tpu_sync/core:xla_raw_transfer_headers",
    ],
)

cc_library(
    name = "torch_tpu_utils_mock",
    srcs = ["torch_tpu_utils_mock.cc"],
    hdrs = [
        "torch_tpu_utils.h",
        "torch_tpu_utils_mock.h",
    ],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    deps = [
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "@xla//xla/pjrt:pjrt_client",
        "//tpu_sync/core:raw_transfer_core",
    ],
)

cc_library(
    name = "torch_utils_mock",
    srcs = ["torch_utils.cc"],
    hdrs = ["torch_utils.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":torch_tpu_utils_mock",
        "@torch_tpu//shims/torch:aten_headers",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:xla_raw_transfer_headers",
    ],
)

cc_library(
    name = "kv_cache_manager_torch_mock",
    srcs = ["kv_cache_manager.cc"],
    hdrs = ["kv_cache_manager.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":torch_utils_mock",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        "//tpu_sync/core:buffer_utils",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/core:kv_manager_holder",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/core:utils",
        "//tpu_sync/core:xla_raw_transfer_headers",
        "//tpu_sync/core/controller:controller_client",
        "//tpu_sync/core/controller:worker_service_server",
        "//tpu_sync/kv_cache:kv_cache_listener",
        "//tpu_sync/transport:block_transport",
        "//tpu_sync/transport:peer_endpoint",
    ],
)

cc_library(
    name = "weight_synchronizer_torch_mock",
    srcs = ["weight_synchronizer.cc"],
    hdrs = ["weight_synchronizer.h"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        # buildcleaner: keep
        ":torch_tpu_tensor_buffer_headers",
        ":torch_tpu_utils_mock",
        ":torch_utils_mock",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        "@xla//xla:future",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
    ],
)

cc_library(
    name = "weight_synchronizer_torch_core_lib",
    srcs = [
        "weight_synchronizer.cc",
    ],
    hdrs = [
        "weight_synchronizer.h",
    ],
    copts = [
        "-std=c++20",
        "-fexceptions",
        "-frtti",
    ],
    defines = ["WITHOUT_PYTHON"],
    features = [
        "-use_header_modules",
    ],
    tags = ["nobuilder"],
    deps = [
        ":torch_utils_mock",
        "//tpu_sync/core:numa_thread_pool",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@torch_tpu//csrc/api:tensor_buffer",
        "@xla//xla:future",
    ],
)

cc_test(
    name = "kv_cache_manager_test",
    srcs = ["kv_cache_manager_test.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":kv_cache_manager_torch_mock",
        ":torch_tpu_utils_mock",
        "//tpu_sync/core/controller:controller_service",
        "//tpu_sync/core/controller:test_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@torch_tpu//shims/torch",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        "@torch_tpu//shims/torch/c10/core:base_headers",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "kv_cache_manager_transfer_test",
    srcs = ["kv_cache_manager_transfer_test.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":kv_cache_manager_torch_mock",
        ":torch_tpu_utils_mock",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@torch_tpu//shims/torch",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        "@torch_tpu//shims/torch/c10/core:base_headers",
        "@xla//xla:literal",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/tsl/platform:status_matchers",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "torch_raw_transfer_test",
    srcs = ["torch_raw_transfer_test.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":torch_raw_transfer_torch_mock",
        ":torch_tpu_utils_mock",
        "//tpu_sync/core:raw_dma_pacer",
        "@com_google_absl//absl/status:status_matchers",
        "@torch_tpu//shims/torch",
        "@torch_tpu//shims/torch:aten_headers",
        "@torch_tpu//shims/torch:torch_headers",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "weight_synchronizer_core_test",
    srcs = ["weight_synchronizer_core_test.cc"],
    copts = [
        "-std=c++20",
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":weight_synchronizer_torch_mock",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@torch_tpu//shims/torch",
        "@torch_tpu//shims/torch:torch_headers",
        "@xla//xla:literal",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/tsl/platform:statusor",
    ],
)

py_test(
    name = "kv_cache_manager_test_py",
    srcs = ["kv_cache_manager_test.py"],
    main = "kv_cache_manager_test.py",
    tags = [
        "cpu:8",
        "notap",
        "requires-accel-hbm",
        "requires-ghostlite:8",
        "requires-net:external",
    ],
    deps = [
        ":_tpu_raiden_torch",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@pypi//numpy",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

py_test(
    name = "torch_raw_transfer_perf_test_gl",
    timeout = "long",
    srcs = ["torch_raw_transfer_perf_test.py"],
    main = "torch_raw_transfer_perf_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-ghostlite:8",
        "requires-net:external",
    ],
    deps = [
        ":_torch_raw_transfer",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

py_test(
    name = "torch_raw_transfer_perf_test_gf",
    timeout = "eternal",
    srcs = ["torch_raw_transfer_perf_test.py"],
    main = "torch_raw_transfer_perf_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-ghostfish:4",
        "requires-net:external",
    ],
    deps = [
        ":_torch_raw_transfer",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

py_test(
    name = "weight_synchronization_perf_gl",
    timeout = "long",
    srcs = ["weight_synchronization_perf_test.py"],
    main = "weight_synchronization_perf_test.py",
    tags = [
        "cpu:8",
        "notap",
        "requires-accel-hbm",
        "requires-ghostlite:8",
        "requires-net:external",
    ],
    deps = [
        "//pyglib/contrib/g3_multiprocessing",
        "//tpu_sync/api/torch:weight_synchronizer_torch_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@pypi//numpy",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

test_suite(
    name = "torch_raw_transfer_perf_test",
    tests = [
        ":torch_raw_transfer_perf_test_gf",
        ":torch_raw_transfer_perf_test_gl",
    ],
)

py_test(
    name = "torch_raw_transfer_test_gl",
    timeout = "long",
    srcs = ["torch_raw_transfer_test.py"],
    main = "torch_raw_transfer_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-ghostlite:8",
        "requires-net:external",
    ],
    deps = [
        "//tpu_sync/api/torch:raw_transfer",
        "@com_google_absl_py//absl/testing:absltest",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

py_test(
    name = "torch_raw_transfer_test_gf",
    timeout = "long",
    srcs = ["torch_raw_transfer_test.py"],
    main = "torch_raw_transfer_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-ghostfish:4",
        "requires-net:external",
    ],
    deps = [
        "//tpu_sync/api/torch:raw_transfer",
        "@com_google_absl_py//absl/testing:absltest",
        "@torch_tpu//shims/torch:pytorch",
        "@torch_tpu//src/torch_tpu",
    ],
)

test_suite(
    name = "torch_raw_transfer_test_py",
    tests = [
        ":torch_raw_transfer_test_gf",
        ":torch_raw_transfer_test_gl",
    ],
)

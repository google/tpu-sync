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
load("@rules_python//python:defs.bzl", "py_library", "py_test")

package(default_visibility = ["//visibility:public"])

config_setting(
    name = "wheel_build",
    values = {"define": "raiden_wheel_build=true"},
)

_X86_MARCH_COPTS = select({
    "@platforms//cpu:x86_64": ["-march=x86-64-v2"],
    "//conditions:default": [],
})

cc_library(
    name = "kv_cache_manager_jax",
    srcs = [
        "kv_cache_manager.cc",
    ],
    hdrs = [
        "kv_cache_manager.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":jax_utils",
        ":utils",
        "//tpu_sync/core:buffer_utils",
        "//tpu_sync/core:host_memory_allocator",
        "//tpu_sync/core:kv_manager_holder",
        "//tpu_sync/core:metrics_collector",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/core:utils",
        "//tpu_sync/core/controller:controller_client",
        "//tpu_sync/core/controller:worker_service_server",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/kv_cache_offload/backends:backend",
        "//tpu_sync/transport:peer_endpoint",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/tsl/platform:logging",
    ],
)

cc_library(
    name = "jax_compat",
    srcs = ["jax_compat.cc"],
    hdrs = ["jax_compat.h"],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        "//third_party/jax:raiden_jax_version",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:xla_compat",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:raw_buffer",
        "@xla//xla/pjrt/c:pjrt_c_api_raw_buffer_extension_hdrs",
        "@xla//xla/python:nb_numpy",
        "@xla//xla/python:safe_static_init",
        "@xla//xla/python:types",
        "@xla//xla/python/ifrt",
        "@xla//xla/python/pjrt_ifrt",
        "@xla//xla/tsl/python/lib/core:numpy",
    ],
)

cc_library(
    name = "jax_utils",
    hdrs = [
        "jax_utils.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":jax_compat",
        ":mock_nanobind",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:xla_compat",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
        "@xla//xla:shape_util",
    ],
)

cc_library(
    name = "utils",
    hdrs = [
        "utils.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":jax_utils",
        "@nanobind",
        "@xla//xla/pjrt:pjrt_client",
    ],
)

cc_library(
    name = "nb_statusor",
    hdrs = ["nb_statusor.h"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
    ],
)

nanobind_extension(
    name = "_tpu_raiden_jax",
    srcs = [
        "nb_statusor.h",
        "tpu_raiden_jax_module.cc",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
        "-fvisibility=hidden",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    linkopts = ["-Wl,--exclude-libs,ALL"],
    visibility = ["//visibility:public"],
    deps = [
        ":kv_cache_manager_jax",
        ":nb_statusor",
        ":raw_transfer_jax",
        ":weight_synchronizer_jax",
        ":weight_transfer_engine_bindings",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/kv_cache_offload:kv_cache_store",
        "//tpu_sync/kv_cache_offload:kv_cache_store_backend_factory",
        "//tpu_sync/kv_cache_offload:kv_cache_store_wrapper",
        "//tpu_sync/kv_cache_offload/backends:backend",
        "//tpu_sync/solutions/mooncake:mooncake_provider",
        "//tpu_sync/solutions/mooncake/jax:mooncake_provider_bindings",
        "//tpu_sync/telemetry/python:telemetry_binding",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
        "@xla//xla:future",
        "@xla//xla/pjrt:status_casters",
    ],
)

cc_library(
    name = "kv_cache_manager_ffi",
    srcs = [
        "kv_cache_manager_ffi.cc",
    ],
    hdrs = [
        "kv_cache_manager_ffi.h",
    ],
    copts = [
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@xla//xla/ffi/api:ffi",
        "@xla//xla/stream_executor:platform",
        "@xla//xla/stream_executor:platform_manager",
        "@xla//xla/stream_executor:stream",
        "@xla//xla/stream_executor:stream_executor_h",
    ],
    alwayslink = 1,
)

nanobind_extension(
    name = "_kv_cache_manager_ffi",
    srcs = [
        "kv_cache_manager_ffi_module.cc",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
        "-fvisibility=hidden",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    linkopts = ["-Wl,--exclude-libs,ALL"],
    visibility = ["//visibility:public"],
    deps = [
        ":kv_cache_manager_ffi",
        ":kv_cache_manager_jax",
        "@xla//xla/stream_executor/host:host_platform",
    ],
)

cc_library(
    name = "weight_synchronizer_ffi",
    srcs = [
        "weight_synchronizer_ffi.cc",
    ],
    hdrs = [
        "weight_synchronizer_ffi.h",
        "weight_synchronizer_ffi_internal.h",
    ],
    copts = [
        "-fexceptions",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    tags = ["manual"],
    visibility = ["//visibility:public"],
    deps = [
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/transport:block_transport_delegate",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "//tpu_sync/weight_sync/delta:segment_encoder",
        "//tpu_sync/weight_sync/delta:segment_format",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@xla//xla/ffi/api:ffi",
        "@xla//xla/stream_executor:device_address",
        "@xla//xla/stream_executor:platform",
        "@xla//xla/stream_executor:platform_manager",
        "@xla//xla/stream_executor:stream",
        "@xla//xla/stream_executor:stream_executor_h",
    ],
    alwayslink = 1,
)

nanobind_extension(
    name = "_weight_synchronizer_ffi",
    srcs = [
        "weight_synchronizer_ffi_module.cc",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ] + _X86_MARCH_COPTS,
    features = [
        "-use_header_modules",
    ],
    tags = [
        "manual",
        "nobuilder",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":weight_synchronizer_ffi",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@nanobind",
    ],
)

cc_library(
    name = "weight_transfer_engine_bindings",
    srcs = ["weight_transfer_engine_bindings.cc"],
    hdrs = ["weight_transfer_engine_bindings.h"],
    copts = [
        "-fexceptions",
        "-frtti",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":jax_compat",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/weight_sync:pjrt_host_staging_store",
        "//tpu_sync/weight_sync:weight_transfer_engine",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
    ],
)

cc_library(
    name = "weight_synchronizer_jax",
    srcs = [
        "weight_synchronizer.cc",
    ],
    hdrs = [
        "weight_synchronizer.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    features = [
        "-use_header_modules",
    ],
    tags = ["manual"],
    visibility = ["//visibility:public"],
    deps = [
        ":utils",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@xla//xla:future",
    ],
    alwayslink = 1,
)

# Removed _weight_synchronizer (consolidated into _tpu_raiden_jax)

cc_library(
    name = "mock_nanobind",
    hdrs = [
        "mock_nanobind.h",
    ],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    visibility = ["//visibility:private"],
)

nanobind_extension(
    name = "_raw_transfer",
    srcs = [
        "mock_nanobind.h",
        "raw_transfer.cc",
        "raw_transfer_internal.h",
    ],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
        "-frtti",
        "-fvisibility=hidden",
    ],
    features = ["-use_header_modules"],
    linkopts = ["-Wl,--exclude-libs,ALL"],
    visibility = ["//visibility:public"],
    deps = [
        ":jax_utils",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:raw_transfer_impl",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@xla//xla/pjrt:status_casters",
    ],
)

cc_library(
    name = "kv_cache_manager_ffi_mock",
    srcs = ["kv_cache_manager_ffi.cc"],
    hdrs = [
        "kv_cache_manager_ffi.h",
        "kv_cache_manager_ffi_internal.h",
    ],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@xla//xla/ffi/api:ffi",
        "@xla//xla/stream_executor:platform",
        "@xla//xla/stream_executor:platform_manager",
        "@xla//xla/stream_executor:stream",
        "@xla//xla/stream_executor:stream_executor_h",
    ],
)

cc_test(
    name = "kv_cache_manager_ffi_test",
    srcs = ["kv_cache_manager_ffi_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    deps = [
        ":kv_cache_manager_ffi_mock",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@xla//xla/ffi/api:c_api",
        "@xla//xla/ffi/api:ffi",
        "@xla//xla/stream_executor:platform_manager",
        "@xla//xla/stream_executor/host:host_platform",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_library(
    name = "weight_synchronizer_ffi_mock",
    srcs = ["weight_synchronizer_ffi.cc"],
    hdrs = [
        "weight_synchronizer_ffi.h",
        "weight_synchronizer_ffi_internal.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ] + _X86_MARCH_COPTS,
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/transport:block_transport_delegate",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "//tpu_sync/weight_sync/delta:segment_encoder",
        "//tpu_sync/weight_sync/delta:segment_format",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@xla//xla/ffi/api:ffi",
        "@xla//xla/stream_executor:device_address",
        "@xla//xla/stream_executor:platform",
        "@xla//xla/stream_executor:platform_manager",
        "@xla//xla/stream_executor:stream",
        "@xla//xla/stream_executor:stream_executor_h",
    ],
)

cc_test(
    name = "weight_synchronizer_ffi_test",
    srcs = ["weight_synchronizer_ffi_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_synchronizer_ffi_mock",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/transport:block_transport_delegate",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "//tpu_sync/weight_sync/delta:segment_format",
        "//tpu_sync/weight_sync/delta:segment_reader",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@xla//xla/ffi/api:c_api",
        "@xla//xla/ffi/api:ffi",
        "@xla//xla/stream_executor:platform_manager",
        "@xla//xla/stream_executor/host:host_platform",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_library(
    name = "weight_synchronizer_core_lib",
    srcs = [
        "weight_synchronizer.cc",
    ],
    hdrs = [
        "weight_synchronizer.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    defines = ["WITHOUT_PYTHON"],
    features = [
        "-use_header_modules",
    ],
    deps = [
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/weight_sync:weight_synchronizer_base",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@xla//xla:future",
    ],
)

cc_library(
    name = "raw_transfer_jax",
    srcs = ["raw_transfer.cc"],
    hdrs = [
        "raw_transfer_internal.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":jax_utils",
        ":mock_nanobind",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:raw_transfer_impl",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@nanobind",
        "@rules_python//python/cc:current_py_cc_headers",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_layout",
        "@xla//xla/pjrt:status_casters",
        "@xla//xla/pjrt/c:pjrt_c_api_raw_buffer_external",  # buildcleaner: keep
        "@xla//xla/python:nb_numpy",
        "@xla//xla/python:types",
    ],
)

cc_library(
    name = "raw_transfer_jax_mock",
    srcs = ["raw_transfer.cc"],
    hdrs = [
        "jax_utils.h",
        "mock_nanobind.h",
        "raw_transfer_internal.h",
    ],
    copts = [
        "-fexceptions",
    ],
    defines = ["WITHOUT_PYTHON"],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:raw_transfer_impl",
        "//tpu_sync/core:xla_compat",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:pjrt_layout",
        "@xla//xla/pjrt:raw_buffer",
        "@xla//xla/pjrt:status_casters",
        "@xla//xla/pjrt/c:pjrt_c_api_raw_buffer_external",  # buildcleaner: keep
    ],
)

cc_test(
    name = "raw_transfer_test",
    srcs = ["raw_transfer_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],
    deps = [
        ":raw_transfer_jax_mock",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:xla_compat",
        "@com_google_absl//absl/log:check",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/stream_executor/host:host_platform",
        "@xla//xla/tsl/lib/core:status_test_util",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

py_test(
    name = "kv_cache_manager_test_cpu",
    timeout = "long",
    srcs = ["kv_cache_manager_test.py"],
    args = ["--device_type=cpu"],
    main = "kv_cache_manager_test.py",
    tags = [
        "cpu:4",
    ],
    deps = [
        ":_tpu_raiden_jax",
        ":jax_test_utils",  # buildcleaner: keep
        "//tpu_sync/api/jax:kv_cache_manager_jax_py",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_library(
    name = "weight_synchronizer_ffi_py",
    srcs = ["weight_synchronizer_ffi.py"],
    tags = [
        "manual",
        "nobuilder",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl_py//absl/logging",
        "@jax//jax",
        "@jax//jax/experimental:compute_on",
        "@pypi//numpy",
    ] + select({
        ":wheel_build": [],
        "//conditions:default": [":_weight_synchronizer_ffi"],  # buildcleaner: keep
    }),
)

# Runs the pure-Python helper tests of weight_synchronizer_ffi_test.py on 8
# virtual CPU devices; RAIDEN_FFI_TEST_ALLOW_CPU makes the TPU-only FFI
# round-trip tests skip themselves. Forge caps the cpu:N reservation at 4; the
# virtual device count does not need one core per device.
py_test(
    name = "weight_synchronizer_ffi_test_cpu",
    srcs = ["weight_synchronizer_ffi_test.py"],
    env = {
        "JAX_NUM_CPU_DEVICES": "8",
        "JAX_PLATFORMS": "cpu",
        "RAIDEN_FFI_TEST_ALLOW_CPU": "1",
    },
    main = "weight_synchronizer_ffi_test.py",
    tags = ["cpu:4"],
    deps = [
        ":weight_synchronizer_ffi_py",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_library(
    name = "resharding_planner",
    srcs = ["resharding_planner.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//tpu_sync/kv_cache:nd_slice_math",
        "@jax//jax",
    ],
)

py_test(
    name = "resharding_planner_test",
    srcs = ["resharding_planner_test.py"],
    deps = [
        ":resharding_planner",
        "@com_google_absl_py//absl/testing:absltest",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_library(
    name = "jax_test_utils",
    srcs = ["utils.py"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl_py//absl/flags",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_test(
    name = "utils_test",
    srcs = ["utils_test.py"],
    deps = [
        ":jax_test_utils",
        "@com_google_absl_py//absl/testing:absltest",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_test(
    name = "raw_transfer_perf_vl",
    timeout = "long",
    srcs = ["raw_transfer_perf_test.py"],
    args = ["--benchmark_runs=1"],
    main = "raw_transfer_perf_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-net:external",
        "requires-viperlite:8",
    ],
    deps = [
        ":_raw_transfer",
        ":jax_test_utils",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_test(
    name = "raw_transfer_perf_gf",
    timeout = "long",
    srcs = ["raw_transfer_perf_test.py"],
    args = ["--benchmark_runs=1"],
    main = "raw_transfer_perf_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-ghostfish:4",
        "requires-net:external",
    ],
    deps = [
        ":_raw_transfer",
        ":jax_test_utils",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_test(
    name = "raw_transfer_test_vl",
    timeout = "long",
    srcs = ["raw_transfer_test.py"],
    main = "raw_transfer_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-net:external",
        "requires-viperlite:8",
    ],
    deps = [
        ":_raw_transfer",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_test(
    name = "raw_transfer_test_gf",
    timeout = "long",
    srcs = ["raw_transfer_test.py"],
    main = "raw_transfer_test.py",
    tags = [
        "cpu:8",
        "requires-accel-hbm",
        "requires-ghostfish:4",
        "requires-net:external",
    ],
    deps = [
        ":_raw_transfer",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

py_test(
    name = "weight_synchronization_perf_vl",
    timeout = "long",
    srcs = ["weight_synchronization_perf_test.py"],
    main = "weight_synchronization_perf_test.py",
    tags = [
        "cpu:8",
        "notap",
        "requires-accel-hbm",
        "requires-net:external",
        "requires-viperlite:8",
    ],
    deps = [
        ":jax_test_utils",
        ":resharding_planner",
        ":weight_synchronizer_ffi_py",
        "//tpu_sync/api/jax:weight_synchronizer_jax_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@jax//jax",
        "@pypi//numpy",
    ],
)

cc_library(
    name = "kv_cache_manager_core_lib",
    srcs = ["kv_cache_manager.cc"],
    hdrs = [
        "kv_cache_manager.h",
    ],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    defines = ["WITHOUT_PYTHON"],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/core:buffer_utils",
        "//tpu_sync/core:host_memory_allocator",
        "//tpu_sync/core:kv_manager_holder",
        "//tpu_sync/core:metrics_collector",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/core:utils",
        "//tpu_sync/core/controller:controller_client",
        "//tpu_sync/core/controller:worker_service_server",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/kv_cache_offload/backends:backend",
        "//tpu_sync/transport:peer_endpoint",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/tsl/platform:logging",
    ],
)

cc_test(
    name = "weight_synchronizer_core_test",
    srcs = ["weight_synchronizer_core_test.cc"],
    copts = [
        "-fexceptions",
        "-frtti",
    ],
    features = ["-use_header_modules"],
    tags = [],
    deps = [
        ":weight_synchronizer_core_lib",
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
        "@xla//xla:literal",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_test(
    name = "kv_cache_manager_wrapper_test",
    srcs = ["kv_cache_manager_wrapper_test.cc"],
    copts = [
        "-DWITHOUT_PYTHON",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    tags = [],
    deps = [
        ":kv_cache_manager_core_lib",
        "//tpu_sync/core:buffer",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:staging_arena",
        "//tpu_sync/core/controller:controller_service",
        "//tpu_sync/core/controller:raiden_controller",
        "//tpu_sync/core/controller:test_util",
        "//tpu_sync/kv_cache:kv_cache_manager_with_transfer",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/transport:peer_endpoint",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

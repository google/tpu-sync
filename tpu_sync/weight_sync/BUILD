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

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "tiling_utils",
    srcs = ["tiling_utils.cc"],
    hdrs = ["tiling_utils.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/core:numa_thread_pool",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@highway//:hwy",
        "@xla//xla:shape_util",
        "@xla//xla:util",
    ],
)

cc_library(
    name = "logical_shape",
    srcs = ["logical_shape.cc"],
    hdrs = ["logical_shape.h"],
    deps = [
        "//tpu_sync/rpc:weight_transfer_worker_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

cc_test(
    name = "logical_shape_test",
    srcs = ["logical_shape_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":logical_shape",
        "//tpu_sync/rpc:weight_transfer_worker_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

cc_library(
    name = "weight_version",
    srcs = ["weight_version.cc"],
    hdrs = ["weight_version.h"],
    deps = [
        "//tpu_sync/rpc:weight_transfer_common_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "weight_version_test",
    srcs = ["weight_version_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":weight_version",
        "//tpu_sync/rpc:weight_transfer_common_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "shard_push_entry",
    srcs = ["shard_push_entry.cc"],
    hdrs = ["shard_push_entry.h"],
    deps = [
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "shard_push_entry_test",
    srcs = ["shard_push_entry_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":shard_push_entry",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "weight_synchronizer_base",
    srcs = [
        "weight_synchronizer_base.cc",
        "weight_synchronizer_listener.cc",
    ],
    hdrs = [
        "weight_synchronizer_base.h",
        "weight_synchronizer_listener.h",
    ],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":shard_push_entry",
        ":tiling_utils",
        ":weight_receive_session",
        ":weight_version",
        "//tpu_sync/common:cancel_scope",
        "//tpu_sync/common:trace",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:grpc_control_pipe",
        "//tpu_sync/core:host_memory_allocator",
        "//tpu_sync/core:numa_thread_pool",
        "//tpu_sync/core:raiden_manager_base",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:staging_arena",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/core:xla_raw_transfer_headers",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/rpc:weight_transfer_worker_service_cc_proto",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/transport:block_transport_delegate",
        "//tpu_sync/transport:buffer_push_task",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/delta:segment_format",
        "//tpu_sync/weight_sync/delta:segment_reader",
        "//tpu_sync/weight_sync/delta/tiling:tiled_index_mapper",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@xla//xla:future",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/tsl/concurrency:future",
    ],
    alwayslink = 1,
)

cc_test(
    name = "weight_synchronizer_test",
    srcs = [
        "weight_synchronizer_test.cc",
    ],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    linkopts = ["-Wl,--allow-shlib-undefined"],
    tags = ["no_oss"],
    deps = [
        ":tiling_utils",
        ":weight_synchronizer_base",
        ":weight_version",
        "//tpu_sync/common:cancel_scope",
        "//tpu_sync/core:raiden_manager_base",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/transport:block_transport_delegate",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/delta:segment_encoder",
        "//tpu_sync/weight_sync/delta:segment_format",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@xla//xla:future",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt/c:pjrt_c_api_hdrs",
        "@xla//xla/pjrt/c:pjrt_c_api_raw_buffer_extension_hdrs",
        "@xla//xla/pjrt/plugin/xla_cpu:cpu_client_options",
        "@xla//xla/pjrt/plugin/xla_cpu:xla_cpu_pjrt_client",
    ],
)

cc_test(
    name = "weight_synchronizer_listener_test",
    srcs = ["weight_synchronizer_listener_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    tags = ["no_oss"],
    deps = [
        ":weight_synchronizer_base",
        ":weight_version",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/common/control_pipe:grpc_control_pipe",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/rpc:weight_transfer_worker_service_cc_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@peregrine//peregrine/src/api/v1:psp",
        "@peregrine//peregrine/src/internal/control:message_cc_proto",
        "@peregrine//peregrine/src/internal/control:message_internal_cc_proto",
        "@peregrine//peregrine/src/internal/control:service_cc_grpc_proto",
    ],
)

cc_test(
    name = "tiling_utils_test",
    srcs = ["tiling_utils_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    tags = ["no_oss"],
    deps = [
        ":tiling_utils",
        "//tpu_sync/core:numa_thread_pool",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla:shape_util",
    ],
)

py_test(
    name = "weight_sync_fanout_perf_test",
    size = "large",
    srcs = ["weight_sync_fanout_perf_test.py"],
    shard_count = 6,
    tags = [
        "cpu:4",
        "no_oss",
        "requires-mem:28g",
    ],
    deps = [
        "//tpu_sync/api:common",
        "//tpu_sync/api/jax:weight_synchronizer_jax_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "//tpu_sync/weight_sync/manager:broadcast_engine",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@pypi//numpy",
    ],
)

py_test(
    name = "weight_synchronizer_parity_test",
    size = "medium",
    srcs = ["weight_synchronizer_parity_test.py"],
    tags = [
        "cpu:4",
        "no_oss",
        "requires-mem:16g",
    ],
    deps = [
        "//tpu_sync/api/jax:weight_synchronizer_jax_py",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@pypi//numpy",
    ],
)

py_test(
    name = "weight_synchronizer_parity_torch_test",
    size = "medium",
    srcs = ["weight_synchronizer_parity_test.py"],
    args = ["--framework=torch"],
    main = "weight_synchronizer_parity_test.py",
    tags = [
        "cpu:4",
        "no_oss",
        "requires-mem:16g",
    ],
    deps = [
        "//tpu_sync/api/torch:weight_synchronizer_torch_py",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/testing:absltest",
        "@pypi//numpy",
    ],
)

py_test(
    name = "weight_sync_tp_mismatch_test",
    size = "medium",
    srcs = ["weight_sync_tp_mismatch_test.py"],
    tags = [
        "cpu:4",
        "no_oss",
        "requires-mem:16g",
    ],
    deps = [
        "//tpu_sync/api:common",
        "//tpu_sync/api/jax:weight_synchronizer_jax_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@pypi//numpy",
    ],
)

py_test(
    name = "weight_sync_tp_mismatch_torch_test",
    size = "medium",
    srcs = ["weight_sync_tp_mismatch_test.py"],
    args = ["--framework=torch"],
    main = "weight_sync_tp_mismatch_test.py",
    tags = [
        "cpu:4",
        "no_oss",
        "requires-mem:16g",
    ],
    deps = [
        "//tpu_sync/api:common",
        "//tpu_sync/api/torch:weight_synchronizer_torch_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@com_google_absl_py//absl/testing:absltest",
        "@com_google_absl_py//absl/testing:parameterized",
        "@pypi//numpy",
        "@torch_tpu//shims/torch:pytorch",
    ],
)

py_test(
    name = "weight_sync_tree_relay_checksum_test",
    size = "medium",
    srcs = ["weight_sync_tree_relay_checksum_test.py"],
    tags = [
        "cpu:4",
        "no_oss",
        "requires-mem:16g",
    ],
    deps = [
        "//tpu_sync/api:common",
        "//tpu_sync/api/jax:weight_synchronizer_jax_py",
        "//tpu_sync/rpc:raiden_controller",
        "//tpu_sync/rpc:raiden_service_py_pb2",
        "@com_google_absl_py//absl/flags",
        "@com_google_absl_py//absl/logging",
        "@com_google_absl_py//absl/testing:absltest",
        "@pypi//numpy",
    ],
)

cc_library(
    name = "weight_receive_session",
    srcs = ["weight_receive_session.cc"],
    hdrs = ["weight_receive_session.h"],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:optional",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "weight_receive_session_test",
    srcs = ["weight_receive_session_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_receive_session",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "//tpu_sync/weight_sync/lib:grpc_transport_service",
        "//tpu_sync/weight_sync/lib:grpc_transport_types",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "weight_send_session",
    srcs = ["weight_send_session.cc"],
    hdrs = ["weight_send_session.h"],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "//tpu_sync/weight_sync/lib:grpc_transport_types",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:optional",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "weight_send_session_test",
    srcs = ["weight_send_session_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_receive_session",
        ":weight_send_session",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "//tpu_sync/weight_sync/lib:grpc_transport_service",
        "//tpu_sync/weight_sync/lib:grpc_transport_types",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "weight_grpc_transport_delegate",
    srcs = ["weight_grpc_transport_delegate.cc"],
    hdrs = ["weight_grpc_transport_delegate.h"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_send_session",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_service",
        "//tpu_sync/weight_sync/lib:grpc_transport_types",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "weight_grpc_transport_delegate_test",
    srcs = ["weight_grpc_transport_delegate_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_grpc_transport_delegate",
        ":weight_receive_session",
        ":weight_send_session",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "//tpu_sync/weight_sync/lib:grpc_transport_service",
        "//tpu_sync/weight_sync/lib:grpc_transport_types",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "host_staging_store",
    srcs = ["host_staging_store.cc"],
    hdrs = ["host_staging_store.h"],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "host_staging_store_test",
    srcs = ["host_staging_store_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":host_staging_store",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_library(
    name = "weight_transfer_session_manager",
    srcs = ["weight_transfer_session_manager.cc"],
    hdrs = ["weight_transfer_session_manager.h"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_grpc_transport_delegate",
        ":weight_receive_session",
        ":weight_send_session",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:optional",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "weight_transfer_session_manager_test",
    srcs = ["weight_transfer_session_manager_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_grpc_transport_delegate",
        ":weight_transfer_session_manager",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "//tpu_sync/weight_sync/lib:grpc_transport_service",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "peer_selection_policy",
    srcs = ["peer_selection_policy.cc"],
    hdrs = ["peer_selection_policy.h"],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "peer_selection_policy_test",
    srcs = ["peer_selection_policy_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":peer_selection_policy",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "weight_bundle_registry",
    srcs = ["weight_bundle_registry.cc"],
    hdrs = ["weight_bundle_registry.h"],
    features = ["-use_header_modules"],
    deps = [
        ":peer_selection_policy",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:optional",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "weight_bundle_registry_test",
    srcs = ["weight_bundle_registry_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_bundle_registry",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "transfer_plan_cache",
    srcs = ["transfer_plan_cache.cc"],
    hdrs = ["transfer_plan_cache.h"],
    features = ["-use_header_modules"],
    deps = [
        ":weight_transfer_rpc_traits",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "transfer_plan_cache_test",
    srcs = ["transfer_plan_cache_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":transfer_plan_cache",
        ":weight_transfer_rpc_traits",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:control_dispatcher",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "weight_transfer_rpc_traits",
    hdrs = ["weight_transfer_rpc_traits.h"],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
    ],
)

cc_library(
    name = "weight_transfer_engine",
    srcs = ["weight_transfer_engine.cc"],
    hdrs = ["weight_transfer_engine.h"],
    features = ["-use_header_modules"],
    deps = [
        ":host_staging_store",
        ":transfer_plan_cache",
        ":weight_bundle_registry",
        ":weight_grpc_transport_delegate",
        ":weight_transfer_rpc_traits",
        ":weight_transfer_session_manager",
        "//tpu_sync/common:cancel_scope",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/platform:grpc_credential_factory",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/weight_sync/lib:grpc_transport_client",
        "//tpu_sync/weight_sync/lib:grpc_transport_service",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_library(
    name = "pjrt_host_staging_store",
    srcs = ["pjrt_host_staging_store.cc"],
    hdrs = ["pjrt_host_staging_store.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":host_staging_store",
        ":tiling_utils",
        "//tpu_sync/core:host_memory_allocator",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "weight_transfer_engine_test",
    srcs = ["weight_transfer_engine_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":host_staging_store",
        ":weight_transfer_engine",
        ":weight_transfer_rpc_traits",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "//tpu_sync/transport:transfer_session",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_test(
    name = "pjrt_host_staging_store_test",
    srcs = ["pjrt_host_staging_store_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":pjrt_host_staging_store",
        ":tiling_utils",
        ":weight_transfer_engine",
        ":weight_transfer_rpc_traits",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/core:raw_transfer_core",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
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
    name = "weight_transfer_engine_e2e_test",
    srcs = ["weight_transfer_engine_e2e_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":host_staging_store",
        ":weight_transfer_engine",
        ":weight_transfer_rpc_traits",
        ":weight_transfer_session_manager",
        "//tpu_sync/common/control_pipe:control_dispatcher",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "weight_transfer_manager",
    srcs = ["weight_transfer_manager.cc"],
    hdrs = ["weight_transfer_manager.h"],
    features = ["-use_header_modules"],
    deps = [
        ":job_entity",
        ":parallel_dispatcher",
        ":weight_transfer_engine",
        ":weight_transfer_rpc_traits",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/platform:grpc_credential_factory",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/concurrency:future",
    ],
)

nanobind_extension(
    name = "_weight_transfer_manager",
    srcs = ["weight_transfer_manager_binding.cc"],
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":job_entity",
        ":weight_transfer_manager",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/platform:grpc_credential_factory",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "weight_transfer_manager_test",
    srcs = ["weight_transfer_manager_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":host_staging_store",
        ":job_entity",
        ":weight_transfer_engine",
        ":weight_transfer_manager",
        ":weight_transfer_rpc_traits",
        "//tpu_sync/common/control_pipe:control_dispatcher",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/proto:transfer_plan_cc_proto",
        "//tpu_sync/proto:weight_transfer_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "job_entity",
    srcs = ["job_entity.cc"],
    hdrs = ["job_entity.h"],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "job_entity_test",
    srcs = ["job_entity_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":job_entity",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/platform:statusor",
    ],
)

cc_library(
    name = "parallel_dispatcher",
    srcs = ["parallel_dispatcher.cc"],
    hdrs = ["parallel_dispatcher.h"],
    features = ["-use_header_modules"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_test(
    name = "parallel_dispatcher_test",
    srcs = ["parallel_dispatcher_test.cc"],
    features = ["-use_header_modules"],
    deps = [
        ":parallel_dispatcher",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/concurrency:future",
    ],
)

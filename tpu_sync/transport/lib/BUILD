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

# BUILD file for tpu_raiden transport library package.
# It is only visible to the BlockTransport package.

load("@com_github_google_flatbuffers//:build_defs.bzl", "flatbuffer_cc_library")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

flatbuffer_cc_library(
    name = "chunk_cc_fbs",
    srcs = ["chunk.fbs"],
)

cc_library(
    name = "chunk",
    hdrs = ["chunk.h"],
)

cc_library(
    name = "chunk_serializer",
    srcs = ["chunk_serializer.cc"],
    hdrs = ["chunk_serializer.h"],
    deps = [
        ":chunk",
        ":chunk_cc_fbs",
        "@com_github_google_flatbuffers//:flatbuffers",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

flatbuffer_cc_library(
    name = "metadata_cc_fbs",
    srcs = ["metadata.fbs"],
)

cc_library(
    name = "metadata",
    srcs = ["metadata.cc"],
    hdrs = ["metadata.h"],
    deps = [
        ":metadata_cc_fbs",
        ":transport_adapter",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@peregrine//peregrine/src/api:transport_types",
    ],
)

cc_test(
    name = "metadata_test",
    srcs = ["metadata_test.cc"],
    deps = [
        ":metadata",
        ":transport_adapter",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "chunk_serializer_test",
    srcs = ["chunk_serializer_test.cc"],
    deps = [
        ":chunk",
        ":chunk_serializer",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "transport_metrics_exporter",
    srcs = ["metrics/transport_metrics_exporter.cc"],
    hdrs = ["metrics/transport_metrics_exporter.h"],
    deps = [
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "@com_google_absl//absl/strings:string_view",
        "@peregrine//peregrine/src/api:transport_metrics",
    ],
)

cc_test(
    name = "transport_metrics_exporter_test",
    srcs = ["metrics/transport_metrics_exporter_test.cc"],
    deps = [
        ":transport_metrics_exporter",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/telemetry:mock_metrics_backend",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@peregrine//peregrine/src/api:transport_metrics",
    ],
)

cc_library(
    name = "transport_adapter",
    hdrs = ["adapter/transport_adapter.h"],
    deps = [
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api:transport_types",
    ],
)

cc_library(
    name = "peregrine_transport_adapter",
    srcs = ["adapter/peregrine_transport_adapter.cc"],
    hdrs = ["adapter/peregrine_transport_adapter.h"],
    deps = [
        ":metadata",
        ":transport_adapter",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api:transport",
        "@peregrine//peregrine/src/api:transport_metrics",
        "@peregrine//peregrine/src/api:transport_types",
        "@peregrine//peregrine/src/api:transport_util",
    ],
)

cc_test(
    name = "peregrine_transport_adapter_test",
    srcs = ["adapter/peregrine_transport_adapter_test.cc"],
    deps = [
        ":peregrine_transport_adapter",
        ":transport_adapter",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "socket_write_scheduler",
    hdrs = ["adapter/socket_write_scheduler.h"],
    visibility = ["//visibility:private"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
    ],
)

cc_test(
    name = "socket_write_scheduler_test",
    srcs = ["adapter/socket_write_scheduler_test.cc"],
    deps = [
        ":socket_write_scheduler",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "socket_transport_adapter",
    srcs = ["adapter/socket_transport_adapter.cc"],
    hdrs = ["adapter/socket_transport_adapter.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":chunk",
        ":chunk_serializer",
        ":raw_buffer_transport",
        ":socket_write_scheduler",
        ":transport_adapter",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/fault_injection:hooks",
        "//tpu_sync/telemetry:label_util",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:ip_util",
        "@peregrine//peregrine/src/api/v1:socket_util",
    ],
)

cc_test(
    name = "socket_transport_adapter_test",
    srcs = ["adapter/socket_transport_adapter_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":chunk",
        ":chunk_serializer",
        ":raw_buffer_transport",
        ":socket_transport_adapter",
        ":transport_adapter",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/telemetry:mock_metrics_backend",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@peregrine//peregrine/src/api/v1:socket_util",
    ],
)

cc_library(
    name = "raw_buffer_transport_delegate",
    hdrs = ["raw_buffer_transport_delegate.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/transport:transfer_session",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "raw_buffer_transport",
    srcs = ["raw_buffer_transport.cc"],
    hdrs = ["raw_buffer_transport.h"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    deps = [
        ":chunk",
        ":chunk_serializer",
        ":raw_buffer_transport_delegate",
        "//tpu_sync/common:detached_thread_group",
        "//tpu_sync/core:numa_thread_pool",
        "//tpu_sync/core:tpu_utils",
        "//tpu_sync/fault_injection:hooks",
        "//tpu_sync/telemetry:label_util",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/transport:buffer_push_task",
        "//tpu_sync/transport:transfer_session",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:vlog_is_on",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@peregrine//peregrine/src/api/v1:conn_pool",
        "@peregrine//peregrine/src/api/v1:histogram",
        "@peregrine//peregrine/src/api/v1:ip_util",
        "@peregrine//peregrine/src/api/v1:psp",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@peregrine//peregrine/src/api/v1:socket_util",
    ],
)

cc_test(
    name = "raw_buffer_transport_test",
    srcs = ["raw_buffer_transport_test.cc"],
    copts = [
        "-fno-strict-aliasing",
        "-fexceptions",
    ],
    features = ["-use_header_modules"],
    local_defines = ["ABSL_DEFINE_UNQUALIFIED_STATUS_TESTING_MACROS"],
    deps = [
        ":chunk",
        ":chunk_serializer",
        ":raw_buffer_transport",
        ":raw_buffer_transport_delegate",
        "//tpu_sync/fault_injection:hooks",
        "//tpu_sync/telemetry:metrics_api",
        "//tpu_sync/telemetry:metrics_backend",
        "//tpu_sync/transport:buffer_push_task",
        "//tpu_sync/transport:transfer_session",
        "//tpu_sync/transport/lib/psp:peregrine_control_service",
        "//tpu_sync/transport/lib/psp:psp_syscall_mock",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@peregrine//peregrine/src/api/v1:conn_util",
        "@peregrine//peregrine/src/api/v1:psp",
        "@peregrine//peregrine/src/api/v1:rate_limiter",
        "@peregrine//peregrine/src/api/v1:socket_util",
        "@xla//xla/tsl/concurrency:future",
    ],
)

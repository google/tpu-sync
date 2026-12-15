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

# The store-owned reshard control plane (C++ port of the Python
# rpc/raiden_controller.py pool-reshard path).

load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

RESHARD_COPTS = [
    "-fno-strict-aliasing",
    "-fexceptions",
]

cc_library(
    name = "declaration_types",
    srcs = ["declaration_types.cc"],
    hdrs = ["declaration_types.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "reshard_control_pipe",
    hdrs = ["reshard_control_pipe.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
    ],
)

cc_library(
    name = "work_unit_directory",
    srcs = ["work_unit_directory.cc"],
    hdrs = ["work_unit_directory.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":declaration_types",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "request_block_registry",
    srcs = ["request_block_registry.cc"],
    hdrs = ["request_block_registry.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":declaration_types",
        ":work_unit_directory",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/kv_cache:pool_layout",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_library(
    name = "pool_reshard_planner",
    srcs = ["pool_reshard_planner.cc"],
    hdrs = ["pool_reshard_planner.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":declaration_types",
        ":request_block_registry",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/kv_cache:pool_layout",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "reshard_coordinator",
    srcs = ["reshard_coordinator.cc"],
    hdrs = ["reshard_coordinator.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":declaration_types",
        ":pool_reshard_planner",
        ":request_block_registry",
        ":reshard_control_pipe",
        ":work_unit_directory",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/core:transfer_program_reshard",
        "//tpu_sync/core/controller:raiden_controller",
        "//tpu_sync/proto:transfer_program_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@xla//xla/tsl/concurrency:future",
    ],
)

cc_library(
    name = "reshard_service",
    srcs = ["reshard_service.cc"],
    hdrs = ["reshard_service.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":declaration_types",
        ":request_block_registry",
        ":reshard_control_pipe",
        ":reshard_coordinator",
        ":work_unit_directory",
        "//tpu_sync/common/control_pipe",
        "//tpu_sync/common/control_pipe:control_dispatcher",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/core:transfer_program_reshard",
        "//tpu_sync/core/controller:raiden_controller",
        "//tpu_sync/proto:transfer_program_cc_proto",
        "//tpu_sync/rpc:controller_service_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_binary(
    name = "reshard_sidecar",
    srcs = ["reshard_sidecar_main.cc"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":reshard_service",
        "//tpu_sync/kv_cache_offload:kv_cache_store",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "pool_reshard_planner_streams_test",
    size = "small",
    srcs = ["pool_reshard_planner_streams_test.cc"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    deps = [
        ":pool_reshard_planner",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "reshard_service_test",
    srcs = ["reshard_service_test.cc"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    # Standalone binary: runnable straight from bazel-out without the
    # runfiles solib tree (it can be executed outside bazel).
    linkstatic = True,
    deps = [
        ":declaration_types",
        ":pool_reshard_planner",
        ":request_block_registry",
        ":reshard_client",
        ":reshard_control_pipe",
        ":reshard_coordinator",
        ":reshard_service",
        ":work_unit_directory",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/core:raiden_transfer_endpoint",
        "//tpu_sync/core/controller:controller_client",
        "//tpu_sync/core/controller:raiden_controller",
        "//tpu_sync/core/controller:test_util",
        "//tpu_sync/proto:control_pipe_cc_proto",
        "//tpu_sync/rpc:controller_service_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "reshard_staging_deadlock_test",
    size = "medium",
    srcs = ["reshard_staging_deadlock_test.cc"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    linkstatic = True,
    deps = [
        ":declaration_types",
        ":reshard_coordinator",
        ":reshard_service",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/kv_cache:kv_cache_manager_base",
        "//tpu_sync/kv_cache:pool_layout",
        "//tpu_sync/proto:control_pipe_cc_proto",
        "//tpu_sync/rpc:controller_service_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "reshard_control_pipe_test",
    srcs = ["reshard_control_pipe_test.cc"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    linkstatic = True,
    deps = [
        ":reshard_control_pipe",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/common/control_pipe:control_pipe_types",
        "//tpu_sync/proto:control_pipe_cc_proto",
        "//tpu_sync/rpc:controller_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "reshard_client",
    srcs = ["reshard_client.cc"],
    hdrs = ["reshard_client.h"],
    copts = RESHARD_COPTS,
    features = ["-use_header_modules"],
    visibility = ["//visibility:public"],
    deps = [
        ":reshard_control_pipe",
        "//tpu_sync/common:raiden_id",
        "//tpu_sync/common/control_pipe:control_pipe_interfaces",
        "//tpu_sync/rpc:controller_service_cc_proto",
        "//tpu_sync/rpc:raiden_service_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/time",
    ],
)

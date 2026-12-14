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

load("@rules_cc//cc:defs.bzl", "cc_library")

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
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@xla//xla:shape_util",
        "@xla//xla/pjrt:pjrt_client",
    ],
)

# Needs a GPU: run with --config=cuda. It is manual so that builds without the
# CUDA config do not pick it up. Not exported: it links the GPU plugin statically
# and uses google3 test helpers.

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
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@dlpack",
        "@xla//xla/pjrt:pjrt_client",
        "@xla//xla/pjrt:pjrt_common",
        "@xla//xla/pjrt:pjrt_compiler",
    ],
)

# Needs a GPU: run with --config=cuda.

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
        "@com_google_absl//absl/base:core_headers",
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

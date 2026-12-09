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

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

# Delta weight sync: a segment format for the bytes of a weight shard that
# changed between two rounds, with a host-side encoder, validator and applier.

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "segment_format",
    srcs = ["segment_format.cc"],
    hdrs = ["segment_format.h"],
    deps = [
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "segment_format_test",
    srcs = ["segment_format_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":segment_format",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "segment_encoder",
    srcs = ["segment_encoder.cc"],
    hdrs = ["segment_encoder.h"],
    deps = [
        ":segment_format",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "segment_encoder_test",
    srcs = ["segment_encoder_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":segment_encoder",
        ":segment_format",
        ":segment_test_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "segment_reader",
    srcs = ["segment_reader.cc"],
    hdrs = ["segment_reader.h"],
    deps = [
        ":segment_format",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "segment_reader_test",
    srcs = ["segment_reader_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":segment_encoder",
        ":segment_format",
        ":segment_reader",
        ":segment_test_util",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "delta_end_to_end_test",
    srcs = ["delta_end_to_end_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":segment_encoder",
        ":segment_format",
        ":segment_reader",
        ":segment_test_util",
        "//tpu_sync/weight_sync:tiling_utils",
        "//tpu_sync/weight_sync/delta/tiling:tiled_index_mapper",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@xla//xla:shape_util",
        "@xla//xla:util",
        "@xla//xla:xla_data_proto_cc",
    ],
)

cc_library(
    name = "segment_test_util",
    testonly = True,
    srcs = ["segment_test_util.cc"],
    hdrs = ["segment_test_util.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":segment_format",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
    ],
)

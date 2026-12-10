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

load("@rules_python//python:defs.bzl", "py_library", "py_test")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "common",
    srcs = ["common.py"],
    type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//tpu_sync/telemetry/python:_telemetry_binding_test_ext",
    ],
)

py_test(
    name = "common_test",
    srcs = ["common_test.py"],
    main = "common_test.py",
    type_checking = False,
    deps = [
        ":common",
        "@com_google_absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "weight_sync_common",
    srcs = ["weight_sync_common.py"],
    type_checking = False,
    visibility = ["//visibility:public"],
)

py_test(
    name = "weight_sync_common_test",
    srcs = ["weight_sync_common_test.py"],
    type_checking = False,
    deps = [
        ":weight_sync_common",
        "@com_google_absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "weight_synchronizer_manager",
    srcs = ["weight_synchronizer_manager.py"],
    type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//tpu_sync/rpc:raiden_controller",
    ],
)

py_test(
    name = "weight_synchronizer_manager_test",
    srcs = ["weight_synchronizer_manager_test.py"],
    type_checking = False,
    deps = [
        ":weight_synchronizer_manager",
        "//tpu_sync/rpc:raiden_controller",
        "@com_google_absl_py//absl/testing:absltest",
    ],
)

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
load("@rules_python//python:defs.bzl", "py_library", "py_test")

package(default_visibility = ["//visibility:public"])

py_library(
    name = "run_in_tpu_env",
    srcs = ["run_in_tpu_env.py"],
    type_checking = False,
)

py_test(
    name = "run_in_tpu_env_test",
    srcs = ["run_in_tpu_env_test.py"],
    type_checking = False,
    deps = [":run_in_tpu_env"],
)

py_library(
    name = "pack_jax_wheel",
    srcs = ["pack_jax_wheel.py"],
    type_checking = False,
)

py_test(
    name = "pack_jax_wheel_test",
    srcs = ["pack_jax_wheel_test.py"],
    type_checking = False,
    deps = [":pack_jax_wheel"],
)

py_library(
    name = "strip_wheel_binaries",
    srcs = ["strip_wheel_binaries.py"],
)

cc_binary(
    name = "strip_wheel_binaries_test_fixture",
    testonly = True,
    srcs = ["strip_wheel_binaries_test_fixture.cc"],
)

py_test(
    name = "strip_wheel_binaries_test",
    srcs = ["strip_wheel_binaries_test.py"],
    data = [
        ":strip_wheel_binaries_test_fixture",
    ],
    env = {
        "TEST_ELF_BINARY": "$(rootpath :strip_wheel_binaries_test_fixture)",
    },
    deps = [":strip_wheel_binaries"],
)

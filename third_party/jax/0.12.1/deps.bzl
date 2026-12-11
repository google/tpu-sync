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

"""Dependency revisions for jax 0.12.1.

Values are sourced from JAX's MODULE.bazel to maintain ABI compatibility with
jaxlib.
"""

DEPS = {
    "jax_version": "0.12.1",
    "jaxlib_version": "0.12.1",
    "raiden_jax": 1201,
    "jax_repo": "https://github.com/jax-ml/jax",
    "jax_commit": "f89b64d60e936e8612f15d8d5dd0c0003d5007fb",
    "jax_patches": [
        "third_party/py/jax_remove_local_wheels.patch",
    ],
    "xla_repo": "https://github.com/openxla/xla",
    "xla_commit": "97b8433b3ed82b78b742f751d2c7f510e5d78d25",
    "xla_patches": [
        "third_party/xla/future_sfinae.patch",
        "third_party/xla/attribute_map_static_assert.patch",
        "third_party/xla/attribute_map_cc_static_assert.patch",
    ],
    "rules_ml_toolchain_repo": "https://github.com/google-ml-infra/rules_ml_toolchain",
    "rules_ml_toolchain_commit": "cd8176c0dd2ff1f2f8cf3fc8e098e2577d227235",
    "rules_ml_toolchain_integrity": "sha256-P7BJQ3ExN21wEg+hITdln+PCAFJPiFe9QibjC+1ZXKc=",
    "rules_ml_toolchain_patches": [
        "third_party/rules_ml_toolchain/no_register_toolchains.patch",
        "third_party/jax/0.12.1/patches/rules_ml_toolchain/wrapper_execroot.patch",
    ],
    "absl_repo": "https://github.com/abseil/abseil-cpp",
    "absl_version": "20260526.0",
    "absl_patches": [],
    "libtpu_version": "0.0.53.3",
    "stdlib": "libc++",
}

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

"""Supported and default JAX versions for TPU Raiden."""

DEFAULT_VERSION = "0.11.2"

# JAX releases bundled into multi-ABI tpu_sync_jax wheels by default.
WHEEL_ABIS = [
    "0.11.2",
    "0.12.0",
    "0.12.1",
]

SUPPORTED_VERSIONS = [
    "0.12.1",
    "0.12.0",
    "0.11.2",
    "0.11.1",
    "0.11.0",
    "0.10.2",
    "0.10.1",
    "0.10.0",
]

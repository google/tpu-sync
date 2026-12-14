// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The one file of the DLPack module that includes the PJRT C API client header
// (see tools/jax/check_compat_boundaries.sh).
//
// Unlike jax_compat, nothing here crosses into another XLA build. The module
// links XLA's C API client itself.

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_COMPAT_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_COMPAT_H_

#include <memory>
#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"

namespace tpu_raiden::dlpack {

// Creates a client of the PJRT plugin `plugin_name` with the plugin's create
// `options`. With `library_path`, first loads the plugin from that shared
// library; without it, the plugin has to be registered in the process already.
// A plugin is loaded once: another client with the same path reuses it, and
// another path for the same `plugin_name` returns FailedPrecondition.
// The client is created by this library, so the code that receives it may use
// its PJRT C++ interface.
absl::StatusOr<std::unique_ptr<xla::PjRtClient>> CreatePjRtClient(
    const std::string& plugin_name,
    const std::optional<std::string>& library_path,
    const absl::flat_hash_map<std::string, xla::PjRtValueType>& options);

}  // namespace tpu_raiden::dlpack

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_DLPACK_DLPACK_COMPAT_H_

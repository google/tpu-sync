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

#include "tpu_sync/frameworks/dlpack/dlpack_compat.h"

#include <memory>
#include <optional>
#include <string>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"

namespace tpu_raiden::dlpack {
namespace {

// Guards loading and initializing plugins. The plugin registry of PJRT is not
// thread-safe.
absl::Mutex& PluginMutex() {
  static absl::NoDestructor<absl::Mutex> mu;
  return *mu;
}

// The library path that each plugin was loaded from by this library, by the
// plugin name in lower case, as PJRT registers it.
absl::flat_hash_map<std::string, std::string>& LoadedPaths()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(PluginMutex()) {
  static absl::NoDestructor<absl::flat_hash_map<std::string, std::string>>
      paths;
  return *paths;
}

// Loads `plugin_name` from `library_path` unless it was loaded from there
// before. A failed load is not recorded, so the caller can try another path.
absl::Status LoadPluginOnce(const std::string& plugin_name,
                            const std::string& library_path)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(PluginMutex()) {
  const std::string key = absl::AsciiStrToLower(plugin_name);
  auto it = LoadedPaths().find(key);
  if (it != LoadedPaths().end()) {
    if (it->second == library_path) {
      return absl::OkStatus();
    }
    return absl::FailedPreconditionError(absl::StrCat(
        "PJRT plugin \"", plugin_name, "\" is already loaded from ", it->second,
        ", not ", library_path));
  }
  ABSL_RETURN_IF_ERROR(
      pjrt::LoadPjrtPlugin(plugin_name, library_path).status());
  LoadedPaths().emplace(key, library_path);
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::unique_ptr<xla::PjRtClient>> CreatePjRtClient(
    const std::string& plugin_name,
    const std::optional<std::string>& library_path,
    const absl::flat_hash_map<std::string, xla::PjRtValueType>& options) {
  const PJRT_Api* api = nullptr;
  {
    absl::MutexLock lock(PluginMutex());
    if (library_path.has_value()) {
      ABSL_RETURN_IF_ERROR(LoadPluginOnce(plugin_name, *library_path));
    }
    ABSL_ASSIGN_OR_RETURN(const bool initialized,
                          pjrt::IsPjrtPluginInitialized(plugin_name));
    if (!initialized) {
      ABSL_RETURN_IF_ERROR(pjrt::InitializePjrtPlugin(plugin_name));
    }
    // The registry is only read under the lock. Creating the client does not
    // read it, so that can happen without the lock.
    ABSL_ASSIGN_OR_RETURN(api, pjrt::PjrtApi(plugin_name));
    if (api == nullptr) {
      return absl::InternalError(
          absl::StrCat("PJRT plugin \"", plugin_name, "\" has no API"));
    }
  }
  // TODO(b/592773664): WrapClientAroundCApi leaves the key-value callbacks of
  // PJRT_Client_Create_Args uninitialized when no store is passed. Fix it in
  // XLA. A single-node client does not call them.
  return xla::WrapClientAroundCApi(api, options);
}

}  // namespace tpu_raiden::dlpack

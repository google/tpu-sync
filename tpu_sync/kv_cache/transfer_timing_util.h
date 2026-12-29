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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_TRANSFER_TIMING_UTIL_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_TRANSFER_TIMING_UTIL_H_

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/strings/string_view.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"

namespace tpu_raiden {

struct PhaseWindow {
  std::optional<std::chrono::steady_clock::time_point> start;
  std::optional<std::chrono::steady_clock::time_point> end;

  void RecordStart(std::chrono::steady_clock::time_point now) {
    if (!start.has_value()) start = now;
  }

  void RecordEnd(std::chrono::steady_clock::time_point now) { end = now; }
};

inline int64_t SteadyTimeNs(std::chrono::steady_clock::time_point timestamp) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             timestamp.time_since_epoch())
      .count();
}

inline void AppendPhaseIfStarted(absl::string_view name,
                                 const PhaseWindow& window,
                                 std::chrono::steady_clock::time_point origin,
                                 std::chrono::steady_clock::time_point fallback,
                                 int64_t elapsed_ns,
                                 std::vector<TransferPhaseTiming>* phases) {
  if (!window.start.has_value()) return;
  const int64_t origin_ns = SteadyTimeNs(origin);
  const int64_t start_ns = std::clamp<int64_t>(
      SteadyTimeNs(*window.start) - origin_ns, 0, elapsed_ns);
  const int64_t end_ns = std::clamp<int64_t>(
      SteadyTimeNs(window.end.value_or(fallback)) - origin_ns, start_ns,
      elapsed_ns);
  phases->push_back(TransferPhaseTiming{
      .name = name, .start_offset_ns = start_ns, .end_offset_ns = end_ns});
}

}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_TRANSFER_TIMING_UTIL_H_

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_KV_TRANSFER_SESSION_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_KV_TRANSFER_SESSION_H_

#include <memory>

#include "absl/types/optional.h"
#include "tpu_sync/transport/transfer_session.h"

namespace tpu_raiden {

class TransferPlan;

// KV-cache specialization of TransferSession carrying an optional active
// transfer plan.
//
// Implementations are thread-safe and synchronize session lifecycle state
// internally.
class KVTransferSession : public TransferSession {
 public:
  ~KVTransferSession() override = default;

  // Returns the session's active transfer plan, or absl::nullopt if this
  // session is planless or done.
  virtual absl::optional<std::shared_ptr<const TransferPlan>> plan() const = 0;
};

}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_KV_CACHE_KV_TRANSFER_SESSION_H_

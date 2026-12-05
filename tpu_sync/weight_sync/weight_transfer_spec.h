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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_SPEC_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_SPEC_H_

#include <cstdint>

#include "tpu_sync/rpc/raiden_service.pb.h"

namespace tpu_raiden::weight_sync {

// Per-bundle weight transfer specification.
struct WeightTransferSpec {
  uint64_t bundle_id = 0;
  // Transfer request describing this bundle's schedule/expectations.
  // This v1 StartTransferRequest shall be replaced by the v2 per-bundle
  // transfer spec once available; for now we use the v1 transfer request.
  ::tpu_sync::rpc::StartTransferRequest request;
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_SPEC_H_

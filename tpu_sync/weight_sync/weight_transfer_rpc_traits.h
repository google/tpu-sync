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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_RPC_TRAITS_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_RPC_TRAITS_H_

// IWYU pragma: always_keep

#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"

namespace tpu_raiden {

template <>
struct ControlRpcTraits<::tpu_sync::proto::StartWeightTransferRequest> {
  using Response = ::tpu_sync::proto::StartWeightTransferResponse;
};

template <>
struct ControlRpcTraits<::tpu_sync::proto::WaitWeightTransferRequest> {
  using Response = ::tpu_sync::proto::WaitWeightTransferResponse;
};

template <>
struct ControlRpcTraits<::tpu_sync::proto::InstallWeightsRequest> {
  using Response = ::tpu_sync::proto::InstallWeightsResponse;
};

template <>
struct ControlRpcTraits<::tpu_sync::proto::PublishBundlesRequest> {
  using Response = ::tpu_sync::proto::PublishBundlesResponse;
};

template <>
struct ControlRpcTraits<::tpu_sync::proto::GetAvailablePeersRequest> {
  using Response = ::tpu_sync::proto::GetAvailablePeersResponse;
};

template <>
struct ControlRpcTraits<::tpu_sync::proto::FetchTransferPlanRequest> {
  using Response = ::tpu_sync::proto::FetchTransferPlanResponse;
};

}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_WEIGHT_TRANSFER_RPC_TRAITS_H_

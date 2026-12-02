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

#include "tpu_sync/weight_sync/weight_transfer_controller_client.h"

#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

TEST(WeightTransferControllerClientTest,
     StaticClientExtractsDeduplicatedPeersPerBundle) {
  ::tpu_sync::rpc::StartTransferRequest bundle_0;
  bundle_0.set_uuid(100);
  {
    auto* entry = (*bundle_0.mutable_shard_push_schedules())[0].add_entries();
    entry->add_dst_peers("peer_a:1000");
    entry->add_dst_peers("peer_b:1000");
  }
  {
    auto* entry = (*bundle_0.mutable_shard_push_schedules())[1].add_entries();
    entry->add_dst_peers("peer_b:1000");
    entry->add_dst_peers("peer_c:1000");
  }

  ::tpu_sync::rpc::StartTransferRequest bundle_1;
  bundle_1.set_uuid(100);
  {
    auto* entry = (*bundle_1.mutable_shard_push_schedules())[0].add_entries();
    entry->set_dst_peer("peer_d:2000");
  }

  std::vector<WeightTransferSpec> specs;
  specs.push_back(WeightTransferSpec{.bundle_id = 0, .request = bundle_0});
  specs.push_back(WeightTransferSpec{.bundle_id = 1, .request = bundle_1});

  absl::StatusOr<std::unique_ptr<WeightTransferControllerClient>> client =
      CreateStaticPeerControllerClient(/*uuid=*/100, specs);
  ASSERT_THAT(client, IsOk());

  EXPECT_THAT(
      (*client)->GetAvailablePeers(/*uuid=*/100, /*bundle_id=*/0),
      IsOkAndHolds(ElementsAre("peer_a:1000", "peer_b:1000", "peer_c:1000")));
  EXPECT_THAT((*client)->GetAvailablePeers(/*uuid=*/100, /*bundle_id=*/1),
              IsOkAndHolds(ElementsAre("peer_d:2000")));
  EXPECT_THAT((*client)->GetAvailablePeers(/*uuid=*/100, /*bundle_id=*/99),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT((*client)->GetAvailablePeers(/*uuid=*/999, /*bundle_id=*/0),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(WeightTransferControllerClientTest, StaticClientHandlesEmptySpec) {
  // Empty spec succeeds on Create and returns NotFound if queried.
  WeightTransferSpec bundle{.bundle_id = 0};
  bundle.request.set_uuid(201);
  std::vector<WeightTransferSpec> specs = {std::move(bundle)};
  absl::StatusOr<std::unique_ptr<WeightTransferControllerClient>> empty_client =
      CreateStaticPeerControllerClient(/*uuid=*/201, specs);
  ASSERT_THAT(empty_client, IsOk());
  EXPECT_THAT((*empty_client)->GetAvailablePeers(/*uuid=*/201, /*bundle_id=*/0),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(WeightTransferControllerClientTest, StaticClientValidatesUuidAndPeers) {
  // Duplicate bundle_id.
  {
    std::vector<WeightTransferSpec> specs = {
        WeightTransferSpec{.bundle_id = 5},
        WeightTransferSpec{.bundle_id = 5},
    };
    EXPECT_THAT(CreateStaticPeerControllerClient(/*uuid=*/41, specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Negative uuid.
  {
    WeightTransferSpec bundle{.bundle_id = 0};
    bundle.request.set_uuid(-1);
    std::vector<WeightTransferSpec> specs = {std::move(bundle)};
    EXPECT_THAT(CreateStaticPeerControllerClient(/*uuid=*/0, specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Mismatched uuid.
  {
    WeightTransferSpec bundle{.bundle_id = 0};
    bundle.request.set_uuid(42);
    std::vector<WeightTransferSpec> specs = {std::move(bundle)};
    EXPECT_THAT(CreateStaticPeerControllerClient(/*uuid=*/43, specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Entry with no peers.
  {
    WeightTransferSpec bundle{.bundle_id = 0};
    bundle.request.set_uuid(44);
    (*bundle.request.mutable_shard_push_schedules())[0]
        .add_entries()
        ->set_layer_idx(0);
    std::vector<WeightTransferSpec> specs = {std::move(bundle)};
    EXPECT_THAT(CreateStaticPeerControllerClient(/*uuid=*/44, specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Entry with empty peer string.
  {
    WeightTransferSpec bundle{.bundle_id = 0};
    bundle.request.set_uuid(45);
    (*bundle.request.mutable_shard_push_schedules())[0]
        .add_entries()
        ->add_dst_peers("");
    std::vector<WeightTransferSpec> specs = {std::move(bundle)};
    EXPECT_THAT(CreateStaticPeerControllerClient(/*uuid=*/45, specs),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

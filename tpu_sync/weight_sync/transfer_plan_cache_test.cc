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

#include "tpu_sync/weight_sync/transfer_plan_cache.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_dispatcher.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Gt;
using ::testing::HasSubstr;

::tpu_sync::proto::HostTransferPlan MakeV2HostPlan(
    ::tpu_sync::proto::PlanRole role, int32_t host_id, int32_t tensor_index) {
  ::tpu_sync::proto::HostTransferPlan plan;
  plan.set_role(role);
  plan.set_host_id(host_id);
  ::tpu_sync::proto::TensorTransferPlan* tensor = plan.add_tensors();
  tensor->set_tensor_index(tensor_index);
  tensor->set_staging_format(
      ::tpu_sync::proto::STAGING_FORMAT_ROW_MAJOR_LOGICAL);
  ::tpu_sync::proto::CopyOp* op = tensor->add_ops();
  op->set_src_host(role == ::tpu_sync::proto::PLAN_ROLE_SEND ? host_id : 0);
  op->set_src_local_shard_idx(0);
  ::tpu_sync::proto::DstTarget* target = op->add_dst_targets();
  target->set_host(role == ::tpu_sync::proto::PLAN_ROLE_RECV ? host_id : 0);
  target->add_local_shard_indices(0);
  op->mutable_desc()->set_run_bytes(16);
  return plan;
}

TEST(TransferPlanCacheTest, PutHostPlanStoresAndGetsWithoutEviction) {
  TransferPlanCache cache;

  ABSL_ASSERT_OK(cache.PutHostPlan(
      71, MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 10)));
  ABSL_ASSERT_OK(cache.PutHostPlan(
      72, MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 1, 11)));
  ABSL_ASSERT_OK(cache.PutHostPlan(
      73, MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0, 12)));

  TF_ASSERT_OK_AND_ASSIGN(auto got_send0, cache.Get(71));
  TF_ASSERT_OK_AND_ASSIGN(auto got_send1, cache.Get(72));
  TF_ASSERT_OK_AND_ASSIGN(auto got_recv0, cache.Get(73));
  EXPECT_EQ(got_send0->plan_id, 71u);
  EXPECT_EQ(got_send0->host_plan.tensors(0).tensor_index(), 10);
  EXPECT_EQ(got_send1->host_plan.tensors(0).tensor_index(), 11);
  EXPECT_EQ(got_recv0->host_plan.tensors(0).tensor_index(), 12);

  // Duplicate plan_id fails with AlreadyExists and preserves original entry.
  EXPECT_THAT(
      cache.PutHostPlan(
          71, MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 99)),
      StatusIs(absl::StatusCode::kAlreadyExists, HasSubstr("plan_id=71")));
  EXPECT_THAT(cache.Get(71), IsOkAndHolds(got_send0));

  EXPECT_THAT(cache.Get(999),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("plan_id=999")));
}

TEST(TransferPlanCacheTest, PutHostPlanRejectsInvalidPlans) {
  TransferPlanCache cache;

  ::tpu_sync::proto::HostTransferPlan invalid_host_plan;
  invalid_host_plan.set_role(::tpu_sync::proto::PLAN_ROLE_UNSPECIFIED);
  EXPECT_THAT(cache.PutHostPlan(1, invalid_host_plan),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("role")));

  invalid_host_plan.set_role(static_cast<::tpu_sync::proto::PlanRole>(99));
  EXPECT_THAT(cache.PutHostPlan(1, invalid_host_plan),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("role")));

  invalid_host_plan.set_role(::tpu_sync::proto::PLAN_ROLE_SEND);
  invalid_host_plan.set_host_id(-1);
  EXPECT_THAT(
      cache.PutHostPlan(1, invalid_host_plan),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("host_id >= 0")));

  EXPECT_THAT(cache.Get(1), StatusIs(absl::StatusCode::kNotFound));
}

TEST(TransferPlanCacheTest, GetOrComputeValidatesConfigAndDoesNotCacheErrors) {
  // Default-constructed cache fails on miss but still serves pre-populated
  // plans.
  {
    TransferPlanCache default_cache;
    EXPECT_THAT(default_cache.GetOrCompute(1, absl::ZeroDuration()),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("ControlPipe")));
    ABSL_ASSERT_OK(default_cache.PutHostPlan(
        1, MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 10)));
    TF_ASSERT_OK_AND_ASSIGN(auto cached, default_cache.Get(1));
    EXPECT_THAT(default_cache.GetOrCompute(1, absl::ZeroDuration()),
                IsOkAndHolds(cached));
  }

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> pipe,
                       CreateGrpcControlPipe());

  // Empty transfer_plan_holder fails on miss.
  {
    TransferPlanCache empty_addr_cache(pipe.get(),
                                       /*transfer_plan_holder=*/"");
    EXPECT_THAT(empty_addr_cache.GetOrCompute(1, absl::ZeroDuration()),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("transfer_plan_holder")));
  }

  int attempt = 0;
  pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::FetchTransferPlanRequest>(
          [&attempt](const ControlContext& /*ctx*/,
                     const ::tpu_sync::proto::FetchTransferPlanRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            ++attempt;
            if (attempt == 1) {
              return absl::NotFoundError("plan not compiled yet");
            }
            ::tpu_sync::proto::FetchTransferPlanResponse resp;
            if (attempt == 2) {
              // Mismatched plan_id.
              resp.set_plan_id(req.plan_id() + 1);
              *resp.mutable_host_plan() =
                  MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 7);
              return resp;
            }
            if (attempt == 3) {
              // Invalid host_plan role.
              resp.set_plan_id(req.plan_id());
              resp.mutable_host_plan()->set_role(
                  ::tpu_sync::proto::PLAN_ROLE_UNSPECIFIED);
              return resp;
            }
            resp.set_plan_id(req.plan_id());
            *resp.mutable_host_plan() =
                MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 0, 7);
            return resp;
          });
  TF_ASSERT_OK_AND_ASSIGN(int port, pipe->server()->Start(0));
  ASSERT_THAT(port, Gt(0));
  const std::string orchestrator_addr = absl::StrCat("127.0.0.1:", port);

  TransferPlanCache cache(pipe.get(), orchestrator_addr);
  EXPECT_THAT(cache.GetOrCompute(9, absl::ZeroDuration()),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(cache.Get(9), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(
      cache.GetOrCompute(9, absl::ZeroDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("mismatch")));
  EXPECT_THAT(cache.Get(9), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(cache.GetOrCompute(9, absl::ZeroDuration()),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("role")));
  EXPECT_THAT(cache.Get(9), StatusIs(absl::StatusCode::kNotFound));

  TF_ASSERT_OK_AND_ASSIGN(auto fetched,
                       cache.GetOrCompute(9, absl::ZeroDuration()));
  EXPECT_EQ(fetched->plan_id, 9u);
  EXPECT_EQ(fetched->host_plan.role(), ::tpu_sync::proto::PLAN_ROLE_RECV);
  EXPECT_EQ(fetched->host_plan.tensors(0).tensor_index(), 7);
  EXPECT_EQ(attempt, 4);
  EXPECT_THAT(cache.GetOrCompute(9, absl::ZeroDuration()),
              IsOkAndHolds(fetched));
  EXPECT_EQ(attempt, 4);

  pipe->server()->Stop();
}

TEST(TransferPlanCacheTest,
     GetOrComputeFetchesConcurrentMissesAndValidatesResponses) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ControlPipe> pipe,
                       CreateGrpcControlPipe());

  std::atomic<int> rpc_calls{0};
  pipe->server()
      ->dispatcher()
      .RegisterHandler<::tpu_sync::proto::FetchTransferPlanRequest>(
          [&rpc_calls](const ControlContext& /*ctx*/,
                       const ::tpu_sync::proto::FetchTransferPlanRequest& req)
              -> absl::StatusOr<::tpu_sync::proto::FetchTransferPlanResponse> {
            rpc_calls.fetch_add(1, std::memory_order_relaxed);
            ::tpu_sync::proto::FetchTransferPlanResponse resp;
            resp.set_plan_id(req.plan_id());
            if (req.plan_id() == 100) {
              *resp.mutable_host_plan() =
                  MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, 0, 10);
              return resp;
            }
            if (req.plan_id() == 101) {
              *resp.mutable_host_plan() =
                  MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_RECV, 1, 20);
              return resp;
            }
            if (req.plan_id() == 202) {
              // Invalid: unspecified role on host_plan.
              resp.mutable_host_plan()->set_role(
                  ::tpu_sync::proto::PLAN_ROLE_UNSPECIFIED);
              return resp;
            }
            if (req.plan_id() == 203) {
              // Invalid: negative host_id on host_plan.
              *resp.mutable_host_plan() =
                  MakeV2HostPlan(::tpu_sync::proto::PLAN_ROLE_SEND, -1, 0);
              return resp;
            }
            if (req.plan_id() == 204) {
              // Invalid: missing host_plan.
              return resp;
            }
            return absl::NotFoundError("unknown plan_id");
          });
  TF_ASSERT_OK_AND_ASSIGN(int port, pipe->server()->Start(0));
  TransferPlanCache cache(pipe.get(), absl::StrCat("127.0.0.1:", port));

  // Concurrent misses for the same plan_id converge on one cached plan.
  constexpr int kNumThreads = 6;
  std::vector<absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>>
      results(kNumThreads);
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      results[i] = cache.GetOrCompute(100, absl::ZeroDuration());
    });
  }
  for (std::thread& t : threads) {
    t.join();
  }
  const int calls_after_100 = rpc_calls.load(std::memory_order_relaxed);
  EXPECT_GE(calls_after_100, 1);
  ABSL_ASSERT_OK(results[0]);
  const std::shared_ptr<const CompiledTransferPlan>& plan_100 = *results[0];
  EXPECT_EQ(plan_100->plan_id, 100u);
  EXPECT_EQ(plan_100->host_plan.tensors(0).tensor_index(), 10);
  for (int i = 1; i < kNumThreads; ++i) {
    EXPECT_THAT(results[i], IsOkAndHolds(plan_100));
  }
  // Cache hit sends no extra RPC.
  EXPECT_THAT(cache.GetOrCompute(100, absl::ZeroDuration()),
              IsOkAndHolds(plan_100));
  EXPECT_EQ(rpc_calls.load(std::memory_order_relaxed), calls_after_100);

  // Distinct plan_id fetches independently.
  TF_ASSERT_OK_AND_ASSIGN(auto plan_101,
                       cache.GetOrCompute(101, absl::ZeroDuration()));
  EXPECT_EQ(plan_101->host_plan.role(), ::tpu_sync::proto::PLAN_ROLE_RECV);
  EXPECT_EQ(plan_101->host_plan.tensors(0).tensor_index(), 20);

  // Invalid responses fail and are not cached.
  EXPECT_THAT(cache.GetOrCompute(202, absl::ZeroDuration()),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("role")));
  EXPECT_THAT(cache.Get(202), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(
      cache.GetOrCompute(203, absl::ZeroDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("host_id >= 0")));
  EXPECT_THAT(cache.Get(203), StatusIs(absl::StatusCode::kNotFound));

  EXPECT_THAT(
      cache.GetOrCompute(204, absl::ZeroDuration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("host_plan")));
  EXPECT_THAT(cache.Get(204), StatusIs(absl::StatusCode::kNotFound));

  pipe->server()->Stop();
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

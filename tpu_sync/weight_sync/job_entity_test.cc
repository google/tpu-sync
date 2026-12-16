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

#include "tpu_sync/weight_sync/job_entity.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/tsl/platform/statusor.h"  // IWYU pragma: keep

namespace tpu_raiden::weight_sync {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

TEST(JobEntityTest, CreateAndMultiNicAffinityOrder) {
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity entity,
      JobEntity::Create(
          "trainer-0",
          {
              JobEntity::Worker{
                  .control_endpoint = "10.0.0.1:8000",
                  .devices = {
                      JobEntity::Device{
                          .device_id = 0,
                          .data_endpoints = {"10.0.0.1:9000", "10.0.1.1:9000"},
                      },
                      JobEntity::Device{
                          .device_id = 1,
                          .data_endpoints = {"10.0.1.1:9000", "10.0.0.1:9000"},
                      },
                  },
              },
              JobEntity::Worker{
                  .control_endpoint = "10.0.0.2:8000",
                  .devices = {
                      JobEntity::Device{
                          .device_id = 2,
                          .data_endpoints = {"10.0.0.2:9000", "10.0.1.2:9000"},
                      },
                  },
              },
          }));

  EXPECT_EQ(entity.job_id(), "trainer-0");
  ASSERT_EQ(entity.workers().size(), 2);
  EXPECT_EQ(entity.workers()[0].control_endpoint, "10.0.0.1:8000");
  ASSERT_EQ(entity.workers()[0].devices.size(), 2);
  EXPECT_EQ(entity.workers()[0].devices[0].device_id, 0);
  EXPECT_THAT(entity.workers()[0].devices[0].data_endpoints,
              ElementsAre("10.0.0.1:9000", "10.0.1.1:9000"));
  EXPECT_EQ(entity.workers()[0].devices[1].device_id, 1);
  EXPECT_THAT(entity.workers()[0].devices[1].data_endpoints,
              ElementsAre("10.0.1.1:9000", "10.0.0.1:9000"));
  EXPECT_EQ(entity.workers()[1].control_endpoint, "10.0.0.2:8000");
  ASSERT_EQ(entity.workers()[1].devices.size(), 1);
  EXPECT_EQ(entity.workers()[1].devices[0].device_id, 2);
  EXPECT_THAT(entity.workers()[1].devices[0].data_endpoints,
              ElementsAre("10.0.0.2:9000", "10.0.1.2:9000"));
}

TEST(JobEntityTest, AllowsEmptyDevicesAndEmptyDeviceDataEndpoints) {
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity entity,
      JobEntity::Create(
          "sampler-host-only",
          {
              JobEntity::Worker{.control_endpoint = "10.0.0.1:8000"},
              JobEntity::Worker{
                  .control_endpoint = "10.0.0.2:8000",
                  .devices = {JobEntity::Device{.device_id = 0}},
              },
          }));

  ASSERT_EQ(entity.workers().size(), 2);
  EXPECT_TRUE(entity.workers()[0].devices.empty());
  ASSERT_EQ(entity.workers()[1].devices.size(), 1);
  EXPECT_TRUE(entity.workers()[1].devices[0].data_endpoints.empty());
}

TEST(JobEntityTest, EqualityRespectsEndpointAffinityOrder) {
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity a,
      JobEntity::Create(
          "sampler-0",
          {JobEntity::Worker{
              .control_endpoint = "10.0.0.1:8000",
              .devices = {JobEntity::Device{
                  .device_id = 0,
                  .data_endpoints = {"10.0.0.1:9000", "10.0.1.1:9000"}}}}}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity b,
      JobEntity::Create(
          "sampler-0",
          {JobEntity::Worker{
              .control_endpoint = "10.0.0.1:8000",
              .devices = {JobEntity::Device{
                  .device_id = 0,
                  .data_endpoints = {"10.0.0.1:9000", "10.0.1.1:9000"}}}}}));
  TF_ASSERT_OK_AND_ASSIGN(
      JobEntity reordered,
      JobEntity::Create(
          "sampler-0",
          {JobEntity::Worker{
              .control_endpoint = "10.0.0.1:8000",
              .devices = {JobEntity::Device{
                  .device_id = 0,
                  .data_endpoints = {"10.0.1.1:9000", "10.0.0.1:9000"}}}}}));

  EXPECT_EQ(a, b);
  EXPECT_NE(a, reordered);
}

TEST(JobEntityTest, RejectsEmptyJobIdOrWorkers) {
  EXPECT_THAT(
      JobEntity::Create(
          "", {JobEntity::Worker{.control_endpoint = "10.0.0.1:8000"}}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("job_id")));
  EXPECT_THAT(
      JobEntity::Create("trainer-0", {}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("worker")));
}

TEST(JobEntityTest, RejectsEmptyOrDuplicateControlEndpoints) {
  EXPECT_THAT(JobEntity::Create("trainer-0", {JobEntity::Worker{}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("control_endpoint")));

  EXPECT_THAT(JobEntity::Create(
                  "trainer-0",
                  {
                      JobEntity::Worker{.control_endpoint = "10.0.0.1:8000"},
                      JobEntity::Worker{.control_endpoint = "10.0.0.1:8000"},
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate control_endpoint")));
}

TEST(JobEntityTest, RejectsNegativeOrDuplicateDeviceIds) {
  EXPECT_THAT(
      JobEntity::Create(
          "trainer-0",
          {JobEntity::Worker{.control_endpoint = "10.0.0.1:8000",
                             .devices = {JobEntity::Device{.device_id = -1}}}}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("negative")));

  EXPECT_THAT(
      JobEntity::Create(
          "trainer-0",
          {JobEntity::Worker{.control_endpoint = "10.0.0.1:8000",
                             .devices = {JobEntity::Device{.device_id = 2},
                                         JobEntity::Device{.device_id = 2}}}}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("duplicate device_id")));

  EXPECT_THAT(
      JobEntity::Create(
          "trainer-0",
          {
              JobEntity::Worker{.control_endpoint = "10.0.0.1:8000",
                                .devices = {JobEntity::Device{.device_id = 0},
                                            JobEntity::Device{.device_id = 1}}},
              JobEntity::Worker{.control_endpoint = "10.0.0.2:8000",
                                .devices = {JobEntity::Device{.device_id = 1},
                                            JobEntity::Device{.device_id = 2}}},
          }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("duplicate device_id")));
}

TEST(JobEntityTest, RejectsEmptyOrDuplicateDeviceDataEndpoints) {
  EXPECT_THAT(
      JobEntity::Create(
          "trainer-0",
          {JobEntity::Worker{
              .control_endpoint = "10.0.0.1:8000",
              .devices = {JobEntity::Device{
                  .device_id = 0, .data_endpoints = {"10.0.0.1:9000", ""}}}}}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("empty data_endpoint")));

  EXPECT_THAT(
      JobEntity::Create(
          "trainer-0",
          {JobEntity::Worker{
              .control_endpoint = "10.0.0.1:8000",
              .devices = {JobEntity::Device{
                  .device_id = 0,
                  .data_endpoints = {"10.0.0.1:9000", "10.0.0.1:9000"}}}}}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("duplicate data_endpoint")));
}

}  // namespace
}  // namespace tpu_raiden::weight_sync

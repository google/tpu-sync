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

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace tpu_raiden::weight_sync {

absl::StatusOr<JobEntity> JobEntity::Create(std::string job_id,
                                            std::vector<Worker> workers) {
  if (job_id.empty()) {
    return absl::InvalidArgumentError("JobEntity job_id must not be empty");
  }
  if (workers.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "JobEntity '", job_id, "' must contain at least one worker"));
  }

  absl::flat_hash_set<absl::string_view> seen_control_endpoints;
  seen_control_endpoints.reserve(workers.size());
  absl::flat_hash_set<int64_t> seen_device_ids;

  for (size_t worker_idx = 0; worker_idx < workers.size(); ++worker_idx) {
    const Worker& worker = workers[worker_idx];
    if (worker.control_endpoint.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("JobEntity '", job_id, "' worker ", worker_idx,
                       " control_endpoint must not be empty"));
    }
    if (!seen_control_endpoints.insert(worker.control_endpoint).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "JobEntity '", job_id, "' has duplicate control_endpoint '",
          worker.control_endpoint, "'"));
    }
    for (const Device& device : worker.devices) {
      if (device.device_id < 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("JobEntity '", job_id, "' worker ", worker_idx,
                         " has negative device_id ", device.device_id));
      }
      if (!seen_device_ids.insert(device.device_id).second) {
        return absl::InvalidArgumentError(
            absl::StrCat("JobEntity '", job_id, "' has duplicate device_id ",
                         device.device_id));
      }
      absl::flat_hash_set<absl::string_view> seen_device_endpoints;
      seen_device_endpoints.reserve(device.data_endpoints.size());
      for (const std::string& endpoint : device.data_endpoints) {
        if (endpoint.empty()) {
          return absl::InvalidArgumentError(
              absl::StrCat("JobEntity '", job_id, "' device ", device.device_id,
                           " has empty data_endpoint"));
        }
        if (!seen_device_endpoints.insert(endpoint).second) {
          return absl::InvalidArgumentError(
              absl::StrCat("JobEntity '", job_id, "' device ", device.device_id,
                           " has duplicate data_endpoint '", endpoint, "'"));
        }
      }
    }
  }

  return JobEntity(std::move(job_id), std::move(workers));
}

JobEntity::JobEntity(std::string job_id, std::vector<Worker> workers)
    : job_id_(std::move(job_id)), workers_(std::move(workers)) {}

}  // namespace tpu_raiden::weight_sync

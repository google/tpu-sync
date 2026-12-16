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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_JOB_ENTITY_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_JOB_ENTITY_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace tpu_raiden::weight_sync {

// Immutable value type encapsulating a logical distributed job (for example, a
// trainer or a sampler replica), its participating workers, and the devices
// attached to each worker. Thread-safe for concurrent reads.
class JobEntity {
 public:
  // A single accelerator device attached to a worker.
  struct Device {
    // Unique non-negative device ID within the JobEntity.
    int64_t device_id = -1;
    // Ordered list of data-plane endpoints ("host:port") reachable for this
    // device, e.g., ordered by NIC/NUMA affinity for multi-NIC hosts.
    std::vector<std::string> data_endpoints;

    friend bool operator==(const Device&, const Device&) = default;
  };

  // A single worker host belonging to a JobEntity.
  struct Worker {
    // Control-plane RPC endpoint ("host:port") for transfer control commands.
    std::string control_endpoint;
    // Devices attached to this worker, in local slot order.
    std::vector<Device> devices;

    friend bool operator==(const Worker&, const Worker&) = default;
  };

  // Validates |job_id| and |workers| and constructs a JobEntity.
  // Returns InvalidArgumentError if |job_id| or |workers| is empty, if any
  // worker has an empty or duplicate |control_endpoint|, if any device has a
  // negative or duplicate |device_id| within or across workers, or if any
  // device's |data_endpoints| contains empty or duplicate entries.
  static absl::StatusOr<JobEntity> Create(std::string job_id,
                                          std::vector<Worker> workers);

  const std::string& job_id() const { return job_id_; }
  absl::Span<const Worker> workers() const { return workers_; }

  friend bool operator==(const JobEntity&, const JobEntity&) = default;

 private:
  JobEntity(std::string job_id, std::vector<Worker> workers);

  std::string job_id_;
  std::vector<Worker> workers_;
};

}  // namespace tpu_raiden::weight_sync

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_WEIGHT_SYNC_JOB_ENTITY_H_

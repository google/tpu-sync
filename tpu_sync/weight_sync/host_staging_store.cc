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

#include "tpu_sync/weight_sync/host_staging_store.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"

namespace tpu_raiden::weight_sync {
namespace {

constexpr size_t kHostBufferAlignment = 64;

absl::StatusOr<HostStagingStore::BufferSlot> AllocateAlignedSlot(
    size_t byte_size) {
  HostStagingStore::BufferSlot slot;
  if (byte_size == 0) return slot;
  void* raw_ptr = nullptr;
  if (posix_memalign(&raw_ptr, kHostBufferAlignment, byte_size) != 0 ||
      raw_ptr == nullptr) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "Failed to allocate ", byte_size, " bytes of aligned host staging"));
  }
  std::memset(raw_ptr, 0, byte_size);
  slot.data = absl::MakeSpan(static_cast<uint8_t*>(raw_ptr), byte_size);
  slot.owner = std::shared_ptr<void>(raw_ptr, std::free);
  return slot;
}

std::pair<std::vector<tsl::Promise<>>, std::vector<tsl::Future<>>>
MakePendingReadiness(size_t num_buffers) {
  std::vector<tsl::Promise<>> promises;
  std::vector<tsl::Future<>> futures;
  promises.reserve(num_buffers);
  futures.reserve(num_buffers);
  for (size_t i = 0; i < num_buffers; ++i) {
    auto [promise, future] = tsl::MakePromise<>();
    promises.push_back(std::move(promise));
    futures.push_back(std::move(future));
  }
  return {std::move(promises), std::move(futures)};
}

void ResolvePendingPromises(std::vector<tsl::Promise<>> promises,
                            const absl::Status& status) {
  for (tsl::Promise<>& promise : promises) {
    if (promise) {
      promise.Set(status);
    }
  }
}

}  // namespace

HostStagingStore::HostStagingStore(std::vector<std::vector<BufferSlot>> buffers)
    : buffers_(std::move(buffers)), num_shards_(buffers_[0].size()) {
  auto [promises, futures] = MakePendingReadiness(buffers_.size());
  ready_promises_ = std::move(promises);
  ready_futures_ = std::move(futures);
}

HostStagingStore::~HostStagingStore() {
  std::vector<tsl::Promise<>> pending;
  {
    absl::MutexLock lock(mu_);
    pending = std::move(ready_promises_);
  }
  ResolvePendingPromises(std::move(pending),
                         absl::CancelledError("HostStagingStore destroyed"));
}

absl::StatusOr<std::shared_ptr<HostStagingStore>>
HostStagingStore::CreateAllocated(
    absl::Span<const size_t> buffer_shard_byte_sizes, size_t num_shards) {
  if (buffer_shard_byte_sizes.empty() || num_shards == 0) {
    return absl::InvalidArgumentError("At least one buffer and shard required");
  }
  std::vector<std::vector<BufferSlot>> buffers;
  buffers.reserve(buffer_shard_byte_sizes.size());
  for (size_t byte_size : buffer_shard_byte_sizes) {
    std::vector<BufferSlot> shards;
    shards.reserve(num_shards);
    for (size_t s = 0; s < num_shards; ++s) {
      auto slot = AllocateAlignedSlot(byte_size);
      if (!slot.ok()) return slot.status();
      shards.push_back(*std::move(slot));
    }
    buffers.push_back(std::move(shards));
  }
  return CreateFromBuffers(std::move(buffers));
}

absl::StatusOr<std::shared_ptr<HostStagingStore>>
HostStagingStore::CreateFromBuffers(
    std::vector<std::vector<BufferSlot>> buffers) {
  if (buffers.empty() || buffers[0].empty()) {
    return absl::InvalidArgumentError("At least one buffer and shard required");
  }
  const size_t num_shards = buffers[0].size();
  for (size_t b = 0; b < buffers.size(); ++b) {
    if (buffers[b].size() != num_shards) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Buffer ", b, " shard count ", buffers[b].size(), " != ",
          num_shards));
    }
    for (size_t s = 0; s < num_shards; ++s) {
      const BufferSlot& slot = buffers[b][s];
      if (!slot.data.empty() && slot.data.data() == nullptr) {
        return absl::InvalidArgumentError(
            absl::StrCat("Slot (", b, ", ", s, ") has null data pointer"));
      }
    }
  }
  return std::shared_ptr<HostStagingStore>(
      new HostStagingStore(std::move(buffers)));
}

absl::StatusOr<const HostStagingStore::BufferSlot*> HostStagingStore::GetSlot(
    uint64_t buffer_id, uint32_t shard_id) const {
  if (buffer_id >= buffers_.size() || shard_id >= num_shards_) {
    return absl::OutOfRangeError(absl::StrCat(
        "Slot (", buffer_id, ", ", shard_id, ") out of range"));
  }
  return &buffers_[buffer_id][shard_id];
}

absl::StatusOr<absl::Span<uint8_t>> HostStagingStore::GetMutableBuffer(
    uint64_t buffer_id, uint32_t shard_id) {
  auto slot = GetSlot(buffer_id, shard_id);
  if (!slot.ok()) return slot.status();
  return (*slot)->data;
}

absl::StatusOr<absl::Span<const uint8_t>> HostStagingStore::GetBuffer(
    uint64_t buffer_id, uint32_t shard_id) const {
  auto slot = GetSlot(buffer_id, shard_id);
  if (!slot.ok()) return slot.status();
  return absl::Span<const uint8_t>((*slot)->data.data(), (*slot)->data.size());
}

std::optional<uint64_t> HostStagingStore::uuid() const {
  absl::MutexLock lock(mu_);
  return uuid_;
}

void HostStagingStore::Reset(std::optional<uint64_t> uuid) {
  auto [new_promises, new_futures] = MakePendingReadiness(buffers_.size());
  std::vector<tsl::Promise<>> old_promises;
  {
    absl::MutexLock lock(mu_);
    uuid_ = uuid;
    old_promises = std::move(ready_promises_);
    ready_promises_ = std::move(new_promises);
    ready_futures_ = std::move(new_futures);
  }
  ResolvePendingPromises(std::move(old_promises),
                         absl::CancelledError("HostStagingStore reset"));
}

tsl::Future<> HostStagingStore::GetDataReadyFuture(uint64_t buffer_id) const {
  if (buffer_id >= buffers_.size()) {
    return tsl::Future<>(absl::OutOfRangeError(
        absl::StrCat("Buffer ", buffer_id, " out of range")));
  }
  absl::MutexLock lock(mu_);
  return ready_futures_[buffer_id];
}

absl::Status HostStagingStore::MarkReady(std::optional<uint64_t> buffer_id) {
  if (buffer_id.has_value()) {
    if (*buffer_id >= buffers_.size()) {
      return absl::OutOfRangeError(
          absl::StrCat("Buffer ", *buffer_id, " out of range"));
    }
    tsl::Promise<> promise;
    {
      absl::MutexLock lock(mu_);
      promise = std::move(ready_promises_[*buffer_id]);
    }
    if (promise) promise.Set(absl::OkStatus());
    return absl::OkStatus();
  }

  std::vector<tsl::Promise<>> pending;
  {
    absl::MutexLock lock(mu_);
    pending.reserve(ready_promises_.size());
    for (tsl::Promise<>& promise : ready_promises_) {
      if (promise) pending.push_back(std::move(promise));
    }
  }
  ResolvePendingPromises(std::move(pending), absl::OkStatus());
  return absl::OkStatus();
}

absl::Status HostStagingStore::FailPending(const absl::Status& status) {
  if (status.ok()) {
    return absl::InvalidArgumentError(
        "HostStagingStore::FailPending requires a non-OK status");
  }
  std::vector<tsl::Promise<>> pending;
  {
    absl::MutexLock lock(mu_);
    pending.reserve(ready_promises_.size());
    for (tsl::Promise<>& promise : ready_promises_) {
      if (promise) {
        pending.push_back(std::move(promise));
      }
    }
  }
  ResolvePendingPromises(std::move(pending), status);
  return absl::OkStatus();
}

absl::Status HostStagingStore::StageWeights(uint64_t /*uuid*/) {
  return absl::FailedPreconditionError(
      "HostStagingStore does not support device D2H staging");
}

absl::Status HostStagingStore::InstallWeights(uint64_t /*uuid*/) {
  return absl::FailedPreconditionError(
      "HostStagingStore does not support device H2D installation");
}

}  // namespace tpu_raiden::weight_sync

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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_TRANSPORT_LIB_ADAPTER_SOCKET_WRITE_SCHEDULER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_TRANSPORT_LIB_ADAPTER_SOCKET_WRITE_SCHEDULER_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/log/absl_check.h"

namespace tpu_raiden::transport::lib {

// The adapter serializes all operations with scheduler_mu_. A peer gets one
// turn in ready_ iff it has pending work and a free stream. In particular,
// neither dispatch nor an idle worker visits queues for departed peers.
class SocketWriteScheduler {
 public:
  struct WriteTask {
    uint64_t uuid;
    int stream_idx;
    std::string peer;
    std::function<void()> run;
  };

  explicit SocketWriteScheduler(int parallelism) : parallelism_(parallelism) {}

  void Enqueue(std::unique_ptr<WriteTask> task) {
    auto& queue = peers_[task->peer];
    queue.tasks.push_back(std::move(task));
    if (queue.tasks.size() == 1 && queue.active_streams < parallelism_) {
      ready_.push_back(queue.tasks.front()->peer);
    }
  }

  std::unique_ptr<WriteTask> SelectNextTask() {
    if (ready_.empty()) return nullptr;
    std::string peer = std::move(ready_.front());
    ready_.pop_front();
    auto& queue = peers_.at(peer);
    auto task = std::move(queue.tasks.front());
    queue.tasks.pop_front();
    ++queue.active_streams;
    if (!queue.tasks.empty() && queue.active_streams < parallelism_) {
      ready_.push_back(std::move(peer));
    }
    return task;
  }

  void Complete(const std::string& peer) {
    auto it = peers_.find(peer);
    ABSL_DCHECK(it != peers_.end());
    auto& queue = it->second;
    ABSL_DCHECK_GT(queue.active_streams, 0);
    // Only a transition out of saturation can make a backlogged peer ready.
    // A task may have been enqueued while this stream was running.
    if (queue.active_streams == parallelism_ && !queue.tasks.empty()) {
      ready_.push_back(peer);
    }
    --queue.active_streams;
    if (queue.active_streams == 0 && queue.tasks.empty()) {
      peers_.erase(it);
    }
  }

  size_t NumPeersForTesting() const { return peers_.size(); }

 private:
  struct PeerQueue {
    std::deque<std::unique_ptr<WriteTask>> tasks;
    int active_streams = 0;
  };

  const int parallelism_;
  absl::flat_hash_map<std::string, PeerQueue> peers_;
  std::deque<std::string> ready_;
};

}  // namespace tpu_raiden::transport::lib

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_TRANSPORT_LIB_ADAPTER_SOCKET_WRITE_SCHEDULER_H_

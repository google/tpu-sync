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

#include "tpu_sync/weight_sync/weight_send_session.h"

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/transport/transfer_session.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_client.h"
#include "tpu_sync/weight_sync/lib/grpc_transport_types.h"
#include "tpu_sync/weight_sync/weight_transfer_rpc_traits.h"

namespace tpu_raiden::weight_sync {
namespace {

// Upper bound on total ChunkSpec + gather-payload entries expanded per session
// to prevent memory/CPU amplification DoS and protobuf int Reserve() overflow.
constexpr size_t kMaxChunkItemsPerSession = 1'000'000;
// Upper bound on OS worker threads spawned by HostPlanPushSendSession::Start().
constexpr int kMaxPushSendConcurrency = 64;
// Default worker concurrency for V2 HostTransferPlan push-send sessions.
constexpr int kDefaultHostPlanPushConcurrency = 32;
// Hard upper bound on the PublishBundles seeding phase in Start().
constexpr absl::Duration kMaxPullSendPublishDuration = absl::Minutes(2);

using BundlesByController = std::map<std::string, std::vector<uint64_t>>;

std::string FormatBundlesByController(const BundlesByController& grouped) {
  return absl::StrJoin(grouped, ", ", [](std::string* out, const auto& entry) {
    absl::StrAppend(out, entry.first, "=[", absl::StrJoin(entry.second, ", "),
                    "]");
  });
}

struct WeightChunkBatchKey {
  uint64_t buffer_id = 0;
  uint32_t shard_id = 0;
  uint64_t chunk_batch_id = 0;

  bool operator==(const WeightChunkBatchKey& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const WeightChunkBatchKey& k) {
    return H::combine(std::move(h), k.buffer_id, k.shard_id, k.chunk_batch_id);
  }
};

// Validates and streams an arbitrary N-D V2 CopyDescriptor into ChunkSpecs
// referencing |src_buf| (zero-copy), enforcing |kMaxChunkItemsPerSession|
// across |total_items|.
absl::Status AppendChunksForCopyDescriptor(
    const ::tpu_sync::proto::CopyDescriptor& desc,
    absl::Span<const uint8_t> src_buf, absl::string_view op_ctx,
    std::vector<ChunkSpec>& chunks_out, size_t& total_items) {
  if (desc.src_byte_offset() < 0 || desc.dst_byte_offset() < 0 ||
      desc.run_bytes() <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        op_ctx, " has invalid CopyDescriptor offsets/run_bytes: src_offset=",
        desc.src_byte_offset(), ", dst_offset=", desc.dst_byte_offset(),
        ", run_bytes=", desc.run_bytes()));
  }

  const absl::uint128 src_buf_size = static_cast<absl::uint128>(src_buf.size());
  const absl::uint128 max_i64 =
      static_cast<absl::uint128>(std::numeric_limits<int64_t>::max());
  absl::uint128 max_src_end =
      static_cast<absl::uint128>(desc.src_byte_offset()) +
      static_cast<absl::uint128>(desc.run_bytes());
  absl::uint128 max_dst_end =
      static_cast<absl::uint128>(desc.dst_byte_offset()) +
      static_cast<absl::uint128>(desc.run_bytes());
  if (max_src_end > src_buf_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        op_ctx, " source range exceeds host buffer size ", src_buf.size()));
  }
  if (max_dst_end > max_i64) {
    return absl::InvalidArgumentError(
        absl::StrCat(op_ctx, " destination range overflows int64"));
  }

  struct ActiveLoop {
    uint64_t count = 0;
    uint64_t src_stride = 0;
    uint64_t dst_stride = 0;
  };
  std::vector<ActiveLoop> loops;
  loops.reserve(desc.loops_size());
  for (int i = 0; i < desc.loops_size(); ++i) {
    const ::tpu_sync::proto::StrideLoop& loop = desc.loops(i);
    if (loop.count() <= 0 || loop.src_stride_bytes() < 0 ||
        loop.dst_stride_bytes() < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          op_ctx, " loop[", i, "] has invalid count=", loop.count(),
          ", src_stride=", loop.src_stride_bytes(),
          ", dst_stride=", loop.dst_stride_bytes()));
    }
    const uint64_t count = static_cast<uint64_t>(loop.count());
    const uint64_t src_stride = static_cast<uint64_t>(loop.src_stride_bytes());
    const uint64_t dst_stride = static_cast<uint64_t>(loop.dst_stride_bytes());
    const absl::uint128 src_span =
        static_cast<absl::uint128>(count - 1) * src_stride;
    if (src_span > src_buf_size - max_src_end) {
      return absl::InvalidArgumentError(absl::StrCat(
          op_ctx, " strided source span exceeds host buffer size ",
          src_buf.size()));
    }
    max_src_end += src_span;

    const absl::uint128 dst_span =
        static_cast<absl::uint128>(count - 1) * dst_stride;
    if (dst_span > max_i64 - max_dst_end) {
      return absl::InvalidArgumentError(
          absl::StrCat(op_ctx, " strided destination span overflows int64"));
    }
    max_dst_end += dst_span;

    if (count > 1) {
      loops.push_back(ActiveLoop{
          .count = count,
          .src_stride = src_stride,
          .dst_stride = dst_stride,
      });
    }
  }

  uint64_t eff_run = static_cast<uint64_t>(desc.run_bytes());
  while (!loops.empty() && loops.back().src_stride == eff_run &&
         loops.back().dst_stride == eff_run) {
    eff_run *= loops.back().count;
    loops.pop_back();
  }

  if (loops.empty()) {
    if (1 > kMaxChunkItemsPerSession - total_items) {
      return absl::InvalidArgumentError(absl::StrCat(
          op_ctx, " CopyDescriptor chunk expansion exceeds limit ",
          kMaxChunkItemsPerSession));
    }
    total_items += 1;
    chunks_out.push_back(ScatterChunkSpec{
        .payload = src_buf.subspan(
            static_cast<size_t>(desc.src_byte_offset()),
            static_cast<size_t>(eff_run)),
        .byte_offset = static_cast<uint64_t>(desc.dst_byte_offset()),
    });
    return absl::OkStatus();
  }

  const ActiveLoop inner = loops.back();
  loops.pop_back();
  const bool is_gather = (inner.dst_stride == eff_run);
  const bool is_scatter = !is_gather && (inner.src_stride == eff_run) &&
                          (inner.dst_stride >= eff_run);

  uint64_t num_outer = 1;
  for (const ActiveLoop& outer : loops) {
    if (outer.count > kMaxChunkItemsPerSession / num_outer) {
      return absl::InvalidArgumentError(absl::StrCat(
          op_ctx, " CopyDescriptor chunk expansion exceeds limit ",
          kMaxChunkItemsPerSession));
    }
    num_outer *= outer.count;
  }

  uint64_t items_needed = num_outer;
  if (is_gather || !is_scatter) {
    if (inner.count > kMaxChunkItemsPerSession / num_outer) {
      return absl::InvalidArgumentError(absl::StrCat(
          op_ctx, " CopyDescriptor chunk expansion exceeds limit ",
          kMaxChunkItemsPerSession));
    }
    const uint64_t inner_items = num_outer * inner.count;
    if (is_gather) {
      if (inner_items > kMaxChunkItemsPerSession - num_outer) {
        return absl::InvalidArgumentError(absl::StrCat(
            op_ctx, " CopyDescriptor chunk expansion exceeds limit ",
            kMaxChunkItemsPerSession));
      }
      items_needed = num_outer + inner_items;
    } else {
      items_needed = inner_items;
    }
  }
  if (items_needed > kMaxChunkItemsPerSession - total_items) {
    return absl::InvalidArgumentError(absl::StrCat(
        op_ctx, " CopyDescriptor chunk expansion exceeds limit ",
        kMaxChunkItemsPerSession));
  }
  total_items += static_cast<size_t>(items_needed);

  std::vector<uint64_t> coords(loops.size(), 0);
  uint64_t curr_src = static_cast<uint64_t>(desc.src_byte_offset());
  uint64_t curr_dst = static_cast<uint64_t>(desc.dst_byte_offset());
  while (true) {
    if (is_gather) {
      GatherChunkSpec gather;
      gather.byte_offset = curr_dst;
      gather.payloads.reserve(static_cast<size_t>(inner.count));
      for (uint64_t k = 0; k < inner.count; ++k) {
        gather.payloads.push_back(src_buf.subspan(
            static_cast<size_t>(curr_src + k * inner.src_stride),
            static_cast<size_t>(eff_run)));
      }
      chunks_out.push_back(std::move(gather));
    } else if (is_scatter) {
      chunks_out.push_back(ScatterChunkSpec{
          .payload =
              src_buf.subspan(static_cast<size_t>(curr_src),
                              static_cast<size_t>(inner.count * eff_run)),
          .byte_offset = curr_dst,
          .byte_size = eff_run,
          .byte_stride = inner.dst_stride,
      });
    } else {
      for (uint64_t k = 0; k < inner.count; ++k) {
        chunks_out.push_back(ScatterChunkSpec{
            .payload = src_buf.subspan(
                static_cast<size_t>(curr_src + k * inner.src_stride),
                static_cast<size_t>(eff_run)),
            .byte_offset = curr_dst + k * inner.dst_stride,
        });
      }
    }

    if (loops.empty()) {
      return absl::OkStatus();
    }
    size_t d = loops.size();
    while (d > 0) {
      --d;
      if (coords[d] + 1 < loops[d].count) {
        ++coords[d];
        curr_src += loops[d].src_stride;
        curr_dst += loops[d].dst_stride;
        break;
      }
      curr_src -= coords[d] * loops[d].src_stride;
      curr_dst -= coords[d] * loops[d].dst_stride;
      coords[d] = 0;
      if (d == 0) {
        return absl::OkStatus();
      }
    }
  }
}

struct SelectedHostSendBundle {
  uint64_t bundle_id = 0;
  std::vector<const ::tpu_sync::proto::TensorTransferPlan*> tensors;
};

// Selects the bundles and TensorTransferPlans in |host_plan| matching
// |bundle_ids| (or all bundles/tensors when |bundle_ids| is empty). When
// |host_plan.bundles()| is empty and |host_plan.tensors()| is non-empty, all
// tensors form an implicit bundle with bundle_id == 0.
absl::StatusOr<std::vector<SelectedHostSendBundle>> SelectHostPlanSendBundles(
    const ::tpu_sync::proto::HostTransferPlan& host_plan,
    absl::Span<const uint64_t> bundle_ids) {
  absl::flat_hash_map<int32_t, const ::tpu_sync::proto::TensorTransferPlan*>
      tensor_by_index;
  tensor_by_index.reserve(host_plan.tensors_size());
  for (const ::tpu_sync::proto::TensorTransferPlan& tensor :
       host_plan.tensors()) {
    if (tensor.tensor_index() < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostTransferPlan tensor_index must be non-negative, got ",
          tensor.tensor_index()));
    }
    if (!tensor_by_index.emplace(tensor.tensor_index(), &tensor).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostTransferPlan duplicate tensor_index ", tensor.tensor_index()));
    }
  }

  std::vector<SelectedHostSendBundle> selected;
  if (host_plan.bundles().empty()) {
    if (!bundle_ids.empty()) {
      absl::flat_hash_set<uint64_t> seen_req;
      for (uint64_t bundle_id : bundle_ids) {
        if (!seen_req.insert(bundle_id).second) {
          return absl::InvalidArgumentError(
              absl::StrCat("Duplicate bundle_id ", bundle_id));
        }
        if (bundle_id != 0 || host_plan.tensors().empty()) {
          return absl::NotFoundError(absl::StrCat(
              "Bundle ", bundle_id, " not found in HostTransferPlan"));
        }
      }
    }
    if (!host_plan.tensors().empty()) {
      SelectedHostSendBundle implicit_bundle{.bundle_id = 0};
      implicit_bundle.tensors.reserve(host_plan.tensors_size());
      for (const ::tpu_sync::proto::TensorTransferPlan& tensor :
           host_plan.tensors()) {
        implicit_bundle.tensors.push_back(&tensor);
      }
      selected.push_back(std::move(implicit_bundle));
    }
    return selected;
  }

  absl::flat_hash_map<uint64_t, const ::tpu_sync::proto::TransferBundle*>
      bundle_by_id;
  bundle_by_id.reserve(host_plan.bundles_size());
  absl::flat_hash_set<int32_t> seen_bundle_tensors;
  for (const ::tpu_sync::proto::TransferBundle& bundle : host_plan.bundles()) {
    if (!bundle_by_id.emplace(bundle.bundle_id(), &bundle).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostTransferPlan duplicate bundle_id ", bundle.bundle_id()));
    }
    if (bundle.tensor_indices().empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "HostTransferPlan bundle ", bundle.bundle_id(),
          " must have non-empty tensor_indices"));
    }
    for (int32_t tensor_index : bundle.tensor_indices()) {
      if (!seen_bundle_tensors.insert(tensor_index).second) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostTransferPlan tensor_index ", tensor_index,
            " appears in multiple bundles"));
      }
      if (!tensor_by_index.contains(tensor_index)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostTransferPlan bundle ", bundle.bundle_id(),
            " references missing tensor_index ", tensor_index));
      }
    }
  }
  if (seen_bundle_tensors.size() != tensor_by_index.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostTransferPlan bundles cover ", seen_bundle_tensors.size(), " of ",
        tensor_by_index.size(), " tensors; bundles must partition all tensors"));
  }

  auto append_bundle = [&](const ::tpu_sync::proto::TransferBundle& bundle) {
    SelectedHostSendBundle entry{.bundle_id = bundle.bundle_id()};
    entry.tensors.reserve(bundle.tensor_indices_size());
    for (int32_t tensor_index : bundle.tensor_indices()) {
      entry.tensors.push_back(tensor_by_index.at(tensor_index));
    }
    selected.push_back(std::move(entry));
  };
  if (bundle_ids.empty()) {
    selected.reserve(host_plan.bundles_size());
    for (const ::tpu_sync::proto::TransferBundle& bundle :
         host_plan.bundles()) {
      append_bundle(bundle);
    }
    return selected;
  }

  absl::flat_hash_set<uint64_t> seen_req;
  seen_req.reserve(bundle_ids.size());
  selected.reserve(bundle_ids.size());
  for (uint64_t bundle_id : bundle_ids) {
    if (!seen_req.insert(bundle_id).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate bundle_id ", bundle_id));
    }
    auto it = bundle_by_id.find(bundle_id);
    if (it == bundle_by_id.end()) {
      return absl::NotFoundError(
          absl::StrCat("Bundle ", bundle_id, " not found in HostTransferPlan"));
    }
    append_bundle(*it->second);
  }
  return selected;
}

// Selects the TensorTransferPlans in |host_plan| matching |bundle_ids| (or all
// tensors when |bundle_ids| is empty).
absl::StatusOr<std::vector<const ::tpu_sync::proto::TensorTransferPlan*>>
SelectHostPlanSendTensors(const ::tpu_sync::proto::HostTransferPlan& host_plan,
                          absl::Span<const uint64_t> bundle_ids) {
  ABSL_ASSIGN_OR_RETURN(std::vector<SelectedHostSendBundle> bundles,
                        SelectHostPlanSendBundles(host_plan, bundle_ids));
  std::vector<const ::tpu_sync::proto::TensorTransferPlan*> selected;
  for (const SelectedHostSendBundle& bundle : bundles) {
    selected.insert(selected.end(), bundle.tensors.begin(),
                    bundle.tensors.end());
  }
  return selected;
}
// Active push-send session executing a V2 HostTransferPlan directly over
// GrpcTransportClient::PushChunks with lazy N-D CopyDescriptor streaming,
// ready-order per-tensor dispatch, and 1->N replica fanout.
class HostPlanPushSendSession final
    : public WeightSendSession,
      public std::enable_shared_from_this<HostPlanPushSendSession> {
 public:
  struct OpRef {
    const ::tpu_sync::proto::CopyDescriptor* desc = nullptr;
    absl::Span<const uint8_t> src_buf;
    int32_t src_slot = 0;
  };

  struct BatchSpec {
    uint64_t tensor_index = 0;
    uint32_t dst_slot = 0;
    std::vector<OpRef> ops;
  };

  struct PushWorkItem {
    size_t batch_idx = 0;
    std::string peer;
  };

  struct TensorDispatchGroup {
    uint64_t tensor_index = 0;
    std::vector<PushWorkItem> work_items;
  };

  HostPlanPushSendSession(
      GrpcTransportClient* client, uint64_t uuid,
      std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
      int max_concurrency, std::vector<BatchSpec> batches,
      std::vector<TensorDispatchGroup> tensor_groups, size_t total_work_items,
      WeightSendSessionOptions options)
      : WeightSendSession(uuid, options.deadline,
                          std::move(options.host_buffer_owner),
                          std::move(options.data_ready_future_provider)),
        client_(client),
        host_plan_(std::move(host_plan)),
        batches_(std::move(batches)),
        tensor_groups_(std::move(tensor_groups)),
        total_work_items_(total_work_items),
        max_concurrency_(max_concurrency),
        pending_tensors_(tensor_groups_.size()),
        remaining_work_items_(total_work_items) {}

  ~HostPlanPushSendSession() override {
    Finish(absl::CancelledError("HostPlanPushSendSession destroyed"));
    std::vector<std::thread> workers;
    {
      absl::MutexLock lock(workers_mu_);
      workers = std::move(workers_);
    }
    for (std::thread& worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  void Finish(const absl::Status& status = absl::OkStatus()) override {
    WeightSendSession::Finish(status);
    absl::MutexLock lock(queue_mu_);
    queue_stopped_ = true;
  }

  absl::Status Start() override {
    ABSL_RETURN_IF_ERROR(MarkStarted());
    if (total_work_items_ == 0) {
      Finish(absl::OkStatus());
      return absl::OkStatus();
    }

    const size_t num_workers = std::min<size_t>(
        static_cast<size_t>(max_concurrency_), total_work_items_);
    {
      absl::MutexLock lock(workers_mu_);
      workers_.reserve(num_workers);
      for (size_t i = 0; i < num_workers; ++i) {
        if (!TryBeginInternalOp()) {
          break;
        }
        absl::Cleanup end_op = [this]() { EndInternalOp(); };
        workers_.emplace_back(&HostPlanPushSendSession::WorkerLoop, this);
        std::move(end_op).Cancel();
      }
    }

    std::weak_ptr<HostPlanPushSendSession> weak_self = weak_from_this();
    for (size_t group_idx = 0; group_idx < tensor_groups_.size(); ++group_idx) {
      if (IsDraining()) {
        break;
      }
      const uint64_t tensor_index = tensor_groups_[group_idx].tensor_index;
      tsl::Future<> ready_future =
          GetDataReadyFuture(static_cast<size_t>(tensor_index));
      if (!ready_future.IsValid()) {
        Finish(absl::InternalError(
            absl::StrCat("GetDataReadyFuture returned invalid future for "
                         "tensor_index=",
                         tensor_index)));
        break;
      }
      ready_future.OnReady([weak_self, group_idx](absl::Status ready_status) {
        std::shared_ptr<HostPlanPushSendSession> self = weak_self.lock();
        if (self == nullptr) {
          return;
        }
        if (!ready_status.ok()) {
          self->Finish(ready_status);
          return;
        }
        absl::MutexLock lock(self->queue_mu_);
        if (self->queue_stopped_) {
          return;
        }
        for (const PushWorkItem& item :
             self->tensor_groups_[group_idx].work_items) {
          self->ready_queue_.push_back(item);
        }
        if (self->pending_tensors_ > 0) {
          --self->pending_tensors_;
        }
      });
    }
    return absl::OkStatus();
  }

 private:
  void WorkerLoop() {
    absl::Cleanup end_op = [this]() { EndInternalOp(); };
    const uint64_t chunk_batch_id =
        static_cast<uint64_t>(host_plan_->host_id());

    while (!IsDraining()) {
      PushWorkItem item;
      {
        auto has_work_or_done = [this]()
                                    ABSL_EXCLUSIVE_LOCKS_REQUIRED(queue_mu_) {
                                      return queue_stopped_ ||
                                             !ready_queue_.empty() ||
                                             pending_tensors_ == 0;
                                    };
        absl::MutexLock lock(queue_mu_);
        queue_mu_.Await(absl::Condition(&has_work_or_done));
        if (queue_stopped_ || ready_queue_.empty()) {
          return;
        }
        item = ready_queue_.front();
        ready_queue_.pop_front();
      }

      if (IsDraining()) {
        return;
      }

      const BatchSpec& batch = batches_[item.batch_idx];
      PushChunksRequest request;
      request.uuid = uuid_;
      request.buffer_id = batch.tensor_index;
      request.shard_id = batch.dst_slot;
      request.chunk_batch_id = chunk_batch_id;
      // TODO(raiden-eng): Split large batches at a deterministic byte budget
      // (matching receiver chunk counting) to bound per-RPC gRPC memory on
      // large MoE tensors.
      size_t total_chunk_items = 0;
      for (size_t op_idx = 0; op_idx < batch.ops.size(); ++op_idx) {
        const OpRef& op = batch.ops[op_idx];
        const std::string op_ctx = absl::StrCat(
            "HostPlanPushSendSession (uuid=", uuid_, ", tensor=",
            batch.tensor_index, ", src_slot=", op.src_slot, ", dst_slot=",
            batch.dst_slot, ", op[", op_idx, "])");
        absl::Status build_status = AppendChunksForCopyDescriptor(
            *op.desc, op.src_buf, op_ctx, request.chunks, total_chunk_items);
        if (!build_status.ok()) {
          Finish(build_status);
          return;
        }
      }

      absl::Duration timeout = absl::ZeroDuration();
      if (deadline_ != std::chrono::steady_clock::time_point::max()) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline_) {
          Finish(absl::DeadlineExceededError(
              "HostPlanPushSendSession deadline exceeded before PushChunks"));
          return;
        }
        timeout = absl::FromChrono(deadline_ - now);
      }

      // TODO(raiden-eng): Isolate per-replica failures and report
      // WaitWeightTransferResponse.failed_replicas instead of failing fast.
      absl::Status push_status =
          client_->PushChunks(item.peer, request, timeout);
      if (!push_status.ok()) {
        Finish(push_status);
        return;
      }

      bool all_done = false;
      {
        absl::MutexLock lock(queue_mu_);
        if (remaining_work_items_ > 0) {
          --remaining_work_items_;
        }
        all_done = (remaining_work_items_ == 0);
      }
      if (all_done) {
        Finish(absl::OkStatus());
        return;
      }
    }
  }

  GrpcTransportClient* const client_;
  const std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan_;
  const std::vector<BatchSpec> batches_;
  const std::vector<TensorDispatchGroup> tensor_groups_;
  const size_t total_work_items_;
  const int max_concurrency_;

  absl::Mutex queue_mu_;
  bool queue_stopped_ ABSL_GUARDED_BY(queue_mu_) = false;
  size_t pending_tensors_ ABSL_GUARDED_BY(queue_mu_) = 0;
  size_t remaining_work_items_ ABSL_GUARDED_BY(queue_mu_) = 0;
  std::deque<PushWorkItem> ready_queue_ ABSL_GUARDED_BY(queue_mu_);

  absl::Mutex workers_mu_;
  std::vector<std::thread> workers_ ABSL_GUARDED_BY(workers_mu_);
};

// Passive pull-send session executing a V2 HostTransferPlan lazily on incoming
// PullChunks RPCs, keyed by (buffer_id = tensor_index, shard_id = dst_slot,
// chunk_batch_id = dst_host).
class PullSendSession final
    : public WeightSendSession,
      public std::enable_shared_from_this<PullSendSession> {
 public:
  struct OpRef {
    const ::tpu_sync::proto::CopyDescriptor* desc = nullptr;
    absl::Span<const uint8_t> src_buf;
    int32_t src_slot = 0;
  };

  struct BatchSpec {
    uint64_t tensor_index = 0;
    uint32_t dst_slot = 0;
    int32_t dst_host = 0;
    std::vector<OpRef> ops;
  };

  struct ServeEntry {
    size_t batch_idx = 0;
    size_t expected_pulls = 1;
  };

  PullSendSession(
      uint64_t uuid,
      std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
      std::vector<BatchSpec> batches,
      absl::flat_hash_map<WeightChunkBatchKey, ServeEntry> entries,
      size_t total_expected_pulls, ControlPipe* control_pipe,
      BundlesByController bundles_by_controller,
      std::string publish_peer_endpoint,
      std::chrono::steady_clock::time_point publish_deadline,
      WeightSendSessionOptions options)
      : WeightSendSession(uuid, options.deadline,
                          std::move(options.host_buffer_owner),
                          std::move(options.data_ready_future_provider)),
        host_plan_(std::move(host_plan)),
        batches_(std::move(batches)),
        control_pipe_(control_pipe),
        bundles_by_controller_(std::move(bundles_by_controller)),
        publish_peer_endpoint_(std::move(publish_peer_endpoint)),
        publish_deadline_(publish_deadline),
        entries_(std::move(entries)),
        total_remaining_pulls_(total_expected_pulls) {
    valid_buffer_ids_.reserve(entries_.size());
    for (const auto& [key, unused] : entries_) {
      valid_buffer_ids_.insert(key.buffer_id);
    }
  }

  ~PullSendSession() override {
    Finish(absl::CancelledError("PullSendSession destroyed"));
  }

  tsl::Future<> GetDataReadyFuture(size_t major_dimension_idx) override {
    // Reject unknown/bogus buffer_ids before invoking the caller's provider so
    // an unexpected wire request cannot trigger an out-of-bounds lookup or
    // abort the session; OnPullChunks() will return kNotFound cleanly.
    if (!valid_buffer_ids_.contains(
            static_cast<uint64_t>(major_dimension_idx))) {
      return tsl::Future<>(absl::OkStatus());
    }
    return WeightSendSession::GetDataReadyFuture(major_dimension_idx);
  }

  absl::Status Start() override {
    ABSL_RETURN_IF_ERROR(MarkStarted(/*allow_already_succeeded=*/true));
    bool empty = false;
    {
      absl::MutexLock lock(entries_mu_);
      empty = (total_remaining_pulls_ == 0);
    }
    if (empty) {
      Finish(absl::OkStatus());
      return absl::OkStatus();
    }
    if (!TryBeginInternalOp()) {
      return GetStatus();
    }
    absl::Cleanup end_op = [this]() { EndInternalOp(); };
    LOG(INFO) << "PullSendSession::Start (uuid=" << uuid_
              << ", src_host=" << host_plan_->host_id()
              << ", peer=" << publish_peer_endpoint_
              << "): " << bundles_by_controller_.size()
              << " bundle controller(s): "
              << FormatBundlesByController(bundles_by_controller_);
    const auto max_publish_deadline =
        std::chrono::steady_clock::now() +
        absl::ToChronoMilliseconds(kMaxPullSendPublishDuration);
    const auto effective_publish_deadline =
        std::min({deadline_, publish_deadline_, max_publish_deadline});
    for (const auto& [target_controller, bundle_ids] : bundles_by_controller_) {
      if (IsDraining()) {
        return GetStatus();
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= effective_publish_deadline) {
        absl::Status err = absl::DeadlineExceededError(
            "PullSendSession deadline exceeded before PublishBundles");
        Finish(err);
        return err;
      }
      const absl::Duration timeout =
          absl::FromChrono(effective_publish_deadline - now);
      ::tpu_sync::proto::PublishBundlesRequest pub_req;
      pub_req.set_uuid(uuid_);
      for (uint64_t bundle_id : bundle_ids) {
        pub_req.add_bundle_ids(bundle_id);
      }
      pub_req.set_peer_endpoint(publish_peer_endpoint_);
      absl::Status publish_status =
          control_pipe_->client()
              ->Call(target_controller, pub_req, timeout)
              .status();
      if (!publish_status.ok()) {
        Finish(publish_status);
        return publish_status;
      }
    }
    return absl::OkStatus();
  }

  absl::StatusOr<PullChunksResponse> OnPullChunks(
      const PullChunksRequest& request) override {
    if (request.uuid != uuid_) {
      return absl::InvalidArgumentError(
          absl::StrCat("PullSendSession uuid mismatch: expected ", uuid_,
                       ", got ", request.uuid));
    }
    if (!TryBeginInternalOp()) {
      return absl::FailedPreconditionError(
          "PullSendSession is draining or done");
    }
    absl::Cleanup end_op = [this]() { EndInternalOp(); };

    if (deadline_ != std::chrono::steady_clock::time_point::max() &&
        std::chrono::steady_clock::now() >= deadline_) {
      absl::Status err = absl::DeadlineExceededError(
          "PullSendSession deadline exceeded on PullChunks");
      Finish(err);
      return err;
    }

    tsl::Future<> ready_future =
        GetDataReadyFuture(static_cast<size_t>(request.buffer_id));
    if (!ready_future.IsValid()) {
      absl::Status err = absl::InternalError(
          absl::StrCat("GetDataReadyFuture returned invalid future for "
                       "buffer_id=",
                       request.buffer_id));
      Finish(err);
      return err;
    }
    absl::Status ready_status = ready_future.Await();
    if (!ready_status.ok()) {
      Finish(ready_status);
      return ready_status;
    }
    if (IsDraining()) {
      return absl::FailedPreconditionError(
          "PullSendSession is draining or done");
    }

    const WeightChunkBatchKey key{
        .buffer_id = request.buffer_id,
        .shard_id = request.shard_id,
        .chunk_batch_id = request.chunk_batch_id,
    };
    size_t batch_idx = 0;
    bool all_done = false;
    {
      absl::MutexLock lock(entries_mu_);
      auto it = entries_.find(key);
      if (it == entries_.end()) {
        return absl::NotFoundError(absl::StrCat(
            "No pull entry for buffer_id=", key.buffer_id,
            ", shard_id=", key.shard_id, ", dst_host=", key.chunk_batch_id));
      }
      if (it->second.expected_pulls == 0) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Expected pulls already exhausted for buffer_id=", key.buffer_id,
            ", shard_id=", key.shard_id, ", dst_host=", key.chunk_batch_id));
      }
      batch_idx = it->second.batch_idx;
      --it->second.expected_pulls;
      if (total_remaining_pulls_ > 0) {
        --total_remaining_pulls_;
      }
      all_done = (total_remaining_pulls_ == 0);
    }

    const BatchSpec& batch = batches_[batch_idx];
    PullChunksResponse response;
    size_t total_chunk_items = 0;
    for (size_t op_idx = 0; op_idx < batch.ops.size(); ++op_idx) {
      const OpRef& op = batch.ops[op_idx];
      const std::string op_ctx = absl::StrCat(
          "PullSendSession (uuid=", uuid_, ", tensor=", batch.tensor_index,
          ", src_slot=", op.src_slot, ", dst_host=", batch.dst_host,
          ", dst_slot=", batch.dst_slot, ", op[", op_idx, "])");
      absl::Status build_status = AppendChunksForCopyDescriptor(
          *op.desc, op.src_buf, op_ctx, response.chunks, total_chunk_items);
      if (!build_status.ok()) {
        Finish(build_status);
        return build_status;
      }
    }

    // Transfer the in-flight op lease to response.owner so Done() waits until
    // gRPC finishes writing the zero-copy response payload on the wire.
    std::shared_ptr<PullSendSession> self = shared_from_this();
    std::shared_ptr<const void> buffer_owner = host_buffer_owner_;
    std::move(end_op).Cancel();
    response.owner = std::shared_ptr<const void>(
        nullptr, [self = std::move(self),
                  buffer_owner = std::move(buffer_owner)](const void*) mutable {
          buffer_owner.reset();
          self->EndInternalOp();
        });

    if (all_done) {
      Finish(absl::OkStatus());
    }
    return response;
  }

 private:
  const std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan_;
  const std::vector<BatchSpec> batches_;
  ControlPipe* const control_pipe_;
  const BundlesByController bundles_by_controller_;
  const std::string publish_peer_endpoint_;
  const std::chrono::steady_clock::time_point publish_deadline_;
  absl::flat_hash_set<uint64_t> valid_buffer_ids_;

  absl::Mutex entries_mu_;
  absl::flat_hash_map<WeightChunkBatchKey, ServeEntry> entries_
      ABSL_GUARDED_BY(entries_mu_);
  size_t total_remaining_pulls_ ABSL_GUARDED_BY(entries_mu_) = 0;
};
}  // namespace

WeightSendSession::WeightSendSession(
    uint64_t uuid, std::chrono::steady_clock::time_point deadline,
    std::shared_ptr<const void> host_buffer_owner,
    DataReadyFutureProvider data_ready_future_provider)
    : uuid_(uuid),
      deadline_(deadline),
      host_buffer_owner_(std::move(host_buffer_owner)),
      data_ready_future_provider_(std::move(data_ready_future_provider)) {
  auto [promise, future] = tsl::MakePromise<>();
  done_promise_ = std::move(promise);
  done_future_ = std::move(future);
}

absl::StatusOr<PullChunksResponse> WeightSendSession::OnPullChunks(
    const PullChunksRequest& request) {
  return absl::FailedPreconditionError(
      "WeightSendSession does not serve pull requests");
}

tsl::Future<> WeightSendSession::GetDoneFuture() const { return done_future_; }

void WeightSendSession::Finish(const absl::Status& status) {
  tsl::Promise<> promise_to_set;
  absl::Status terminal_status;
  {
    absl::MutexLock lock(mu_);
    if (!status.ok() && status_.ok()) {
      status_ = status;
    }
    draining_ = true;
    if (in_flight_ == 0 && done_promise_) {
      promise_to_set = std::move(done_promise_);
      terminal_status = status_;
    }
  }
  if (promise_to_set) {
    promise_to_set.Set(std::move(terminal_status));
  }
}

void WeightSendSession::EndOp() {}

bool WeightSendSession::TryBeginInternalOp() {
  absl::MutexLock lock(mu_);
  if (draining_) {
    return false;
  }
  ++in_flight_;
  return true;
}

void WeightSendSession::EndInternalOp() {
  tsl::Promise<> promise_to_set;
  absl::Status terminal_status;
  {
    absl::MutexLock lock(mu_);
    if (in_flight_ > 0) {
      --in_flight_;
    }
    if (draining_ && in_flight_ == 0 && done_promise_) {
      promise_to_set = std::move(done_promise_);
      terminal_status = status_;
    }
  }
  if (promise_to_set) {
    promise_to_set.Set(std::move(terminal_status));
  }
}

absl::Status WeightSendSession::GetStatus() const {
  absl::MutexLock lock(mu_);
  return status_;
}

bool WeightSendSession::IsDraining() const {
  absl::MutexLock lock(mu_);
  return draining_;
}

absl::StatusOr<size_t> WeightSendSession::ResolveStagingSlot(size_t unit) {
  return absl::NotFoundError(
      "WeightSendSession addresses host buffers in place");
}

absl::Status WeightSendSession::OnDataReceived(
    size_t major_dimension_idx, absl::Span<const int> minor_dimension_indices,
    absl::Span<const int> shard_ids) {
  return absl::FailedPreconditionError(
      "WeightSendSession does not receive data");
}

tsl::Future<> WeightSendSession::GetDataReadyFuture(
    size_t major_dimension_idx) {
  if (data_ready_future_provider_) {
    tsl::Future<> future = data_ready_future_provider_(major_dimension_idx);
    if (future.IsValid()) {
      return future;
    }
    return tsl::Future<>(absl::InternalError(
        absl::StrCat("data_ready_future_provider returned invalid future for "
                     "major_dimension_idx=",
                     major_dimension_idx)));
  }
  return tsl::Future<>(absl::OkStatus());
}

absl::optional<std::shared_ptr<const ::tpu_raiden::TransferPlan>>
WeightSendSession::plan() const {
  return std::nullopt;
}

std::chrono::steady_clock::time_point WeightSendSession::deadline() const {
  return deadline_;
}

absl::Status WeightSendSession::MarkStarted(bool allow_already_succeeded) {
  absl::MutexLock lock(mu_);
  if (started_) {
    return absl::FailedPreconditionError(
        "WeightSendSession::Start() already called");
  }
  if (draining_) {
    if (allow_already_succeeded && status_.ok()) {
      started_ = true;
      return absl::OkStatus();
    }
    return !status_.ok() ? status_
                         : absl::FailedPreconditionError(
                               "WeightSendSession is already draining or done");
  }
  started_ = true;
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightSendSession::CreatePushSendSession(
    GrpcTransportClient* client, uint64_t uuid,
    std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
    absl::Span<const uint64_t> bundle_ids,
    absl::Span<const ::tpu_sync::proto::JobEntityProto> dst_jobs,
    ConstHostBufferProvider host_buffer_provider,
    WeightSendSessionOptions options) {
  if (client == nullptr) {
    return absl::InvalidArgumentError(
        "HostPlanPushSendSession requires a non-null GrpcTransportClient");
  }
  if (!host_buffer_provider) {
    return absl::InvalidArgumentError(
        "HostPlanPushSendSession requires a non-empty ConstHostBufferProvider");
  }
  if (host_plan == nullptr) {
    return absl::InvalidArgumentError(
        "HostPlanPushSendSession requires a non-null HostTransferPlan");
  }
  if (host_plan->role() != ::tpu_sync::proto::PLAN_ROLE_SEND) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostPlanPushSendSession requires PLAN_ROLE_SEND, got ",
        ::tpu_sync::proto::PlanRole_Name(host_plan->role())));
  }
  if (host_plan->host_id() < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostPlanPushSendSession requires host_id >= 0, got ",
        host_plan->host_id()));
  }
  if (options.max_concurrency < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "HostPlanPushSendSession max_concurrency must be non-negative, got ",
        options.max_concurrency));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<const ::tpu_sync::proto::TensorTransferPlan*> tensors,
      SelectHostPlanSendTensors(*host_plan, bundle_ids));

  // Group copy ops per tensor by
  // (dst_host, dst_slot = target.local_shard_indices(0)) so all source shards
  // on this sender host targeting the same destination shard share one
  // PushChunksRequest with chunk_batch_id = host_plan->host_id().
  struct BatchDestination {
    size_t batch_idx = 0;
    int32_t dst_host = 0;
    uint32_t dst_slot = 0;
  };
  struct TensorBatches {
    uint64_t tensor_index = 0;
    std::vector<BatchDestination> destinations;
  };
  std::vector<HostPlanPushSendSession::BatchSpec> batches;
  std::vector<TensorBatches> per_tensor_batches;
  per_tensor_batches.reserve(tensors.size());

  for (const ::tpu_sync::proto::TensorTransferPlan* tensor : tensors) {
    const uint64_t tensor_index = static_cast<uint64_t>(tensor->tensor_index());
    absl::flat_hash_map<std::pair<int32_t, uint32_t>, size_t> batch_by_dst;
    TensorBatches tensor_batches{.tensor_index = tensor_index};

    for (int op_idx = 0; op_idx < tensor->ops_size(); ++op_idx) {
      const ::tpu_sync::proto::CopyOp& op = tensor->ops(op_idx);
      if (op.src_host() != host_plan->host_id()) {
        // This host handles only its own local source shards; drop CopyOps
        // belonging to other source hosts.
        continue;
      }
      if (op.src_local_shard_idx() < 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostPlanPushSendSession tensor=", tensor_index, " op[", op_idx,
            "] src_local_shard_idx must be non-negative, got ",
            op.src_local_shard_idx()));
      }
      if (op.dst_targets().empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostPlanPushSendSession tensor=", tensor_index, " op[", op_idx,
            "] dst_targets must not be empty"));
      }
      ABSL_ASSIGN_OR_RETURN(
          absl::Span<const uint8_t> src_buf,
          host_buffer_provider(
              tensor_index,
              static_cast<uint32_t>(op.src_local_shard_idx())));
      for (int t = 0; t < op.dst_targets_size(); ++t) {
        const ::tpu_sync::proto::DstTarget& target = op.dst_targets(t);
        if (target.host() < 0 || target.local_shard_indices().empty() ||
            target.local_shard_indices(0) < 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushSendSession tensor=", tensor_index, " op[", op_idx,
              "] dst_targets[", t, "] has invalid host/local_shard_indices"));
        }
        const uint32_t dst_slot =
            static_cast<uint32_t>(target.local_shard_indices(0));
        auto [it, inserted] =
            batch_by_dst.emplace(std::make_pair(target.host(), dst_slot),
                                 batches.size());
        if (inserted) {
          tensor_batches.destinations.push_back(BatchDestination{
              .batch_idx = batches.size(),
              .dst_host = target.host(),
              .dst_slot = dst_slot,
          });
          batches.push_back(HostPlanPushSendSession::BatchSpec{
              .tensor_index = tensor_index,
              .dst_slot = dst_slot,
          });
        }
        batches[it->second].ops.push_back(HostPlanPushSendSession::OpRef{
            .desc = &op.desc(),
            .src_buf = src_buf,
            .src_slot = op.src_local_shard_idx(),
        });
      }
    }
    if (!tensor_batches.destinations.empty()) {
      per_tensor_batches.push_back(std::move(tensor_batches));
    }
  }

  // Validate hierarchical destination jobs (job -> worker[dst_host] ->
  // device[dst_slot] -> data_endpoints) when there is data to push.
  if (!batches.empty()) {
    if (dst_jobs.empty()) {
      return absl::InvalidArgumentError(
          "HostPlanPushSendSession requires at least one dst_job for "
          "non-empty send plan");
    }
    for (size_t j = 0; j < dst_jobs.size(); ++j) {
      const ::tpu_sync::proto::JobEntityProto& job = dst_jobs[j];
      if (job.workers().empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "HostPlanPushSendSession dst_jobs[", j,
            "].workers must not be empty"));
      }
      for (int w = 0; w < job.workers_size(); ++w) {
        const ::tpu_sync::proto::WorkerEndpoint& worker = job.workers(w);
        if (worker.devices().empty()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushSendSession dst_jobs[", j, "].workers[", w,
              "].devices must not be empty"));
        }
        for (int d = 0; d < worker.devices_size(); ++d) {
          const ::tpu_sync::proto::DeviceEndpoint& device = worker.devices(d);
          if (device.data_endpoints().empty()) {
            return absl::InvalidArgumentError(absl::StrCat(
                "HostPlanPushSendSession dst_jobs[", j, "].workers[", w,
                "].devices[", d, "].data_endpoints must not be empty"));
          }
          for (const std::string& ep : device.data_endpoints()) {
            if (ep.empty()) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "HostPlanPushSendSession dst_jobs[", j, "].workers[", w,
                  "].devices[", d, "] has empty data_endpoint"));
            }
          }
        }
      }
    }
  }

  std::vector<HostPlanPushSendSession::TensorDispatchGroup> tensor_groups;
  tensor_groups.reserve(per_tensor_batches.size());
  size_t total_work_items = 0;
  const size_t num_jobs = dst_jobs.size();
  for (const TensorBatches& tb : per_tensor_batches) {
    HostPlanPushSendSession::TensorDispatchGroup group;
    group.tensor_index = tb.tensor_index;
    group.work_items.reserve(tb.destinations.size() * num_jobs);
    for (const BatchDestination& dest : tb.destinations) {
      for (size_t step = 0; step < num_jobs; ++step) {
        // Rotate starting destination job across sender hosts and batches to
        // reduce receiver incast during 1->N fanout.
        const size_t job_idx =
            (static_cast<size_t>(host_plan->host_id()) + dest.batch_idx +
             step) %
            num_jobs;
        const ::tpu_sync::proto::JobEntityProto& job = dst_jobs[job_idx];
        if (dest.dst_host >= job.workers_size()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushSendSession dst_jobs[", job_idx,
              "] missing worker for dst_host=", dest.dst_host,
              " (workers_size=", job.workers_size(), ")"));
        }
        const ::tpu_sync::proto::WorkerEndpoint& worker =
            job.workers(dest.dst_host);
        if (dest.dst_slot >= static_cast<uint32_t>(worker.devices_size())) {
          return absl::InvalidArgumentError(absl::StrCat(
              "HostPlanPushSendSession dst_jobs[", job_idx, "].workers[",
              dest.dst_host, "] missing device for dst_slot=", dest.dst_slot,
              " (devices_size=", worker.devices_size(), ")"));
        }
        const ::tpu_sync::proto::DeviceEndpoint& device =
            worker.devices(static_cast<int>(dest.dst_slot));
        // Route directly to the device's NUMA/NIC-ordered data_endpoints,
        // striping across rails when multiple endpoints are provided.
        const std::string& peer = device.data_endpoints(static_cast<int>(
            (dest.batch_idx + job_idx) % device.data_endpoints_size()));
        group.work_items.push_back(HostPlanPushSendSession::PushWorkItem{
            .batch_idx = dest.batch_idx,
            .peer = peer,
        });
      }
    }
    total_work_items += group.work_items.size();
    tensor_groups.push_back(std::move(group));
  }

  const int max_concurrency =
      options.max_concurrency > 0
          ? std::min(options.max_concurrency, kMaxPushSendConcurrency)
          : kDefaultHostPlanPushConcurrency;

  return std::make_shared<HostPlanPushSendSession>(
      client, uuid, std::move(host_plan), max_concurrency, std::move(batches),
      std::move(tensor_groups), total_work_items, std::move(options));
}

absl::StatusOr<std::shared_ptr<::tpu_raiden::TransferSession>>
WeightSendSession::CreatePullSendSession(
    uint64_t uuid,
    std::shared_ptr<const ::tpu_sync::proto::HostTransferPlan> host_plan,
    absl::Span<const uint64_t> bundle_ids,
    ConstHostBufferProvider host_buffer_provider,
    WeightSendSessionOptions options) {
  if (uuid == 0) {
    return absl::InvalidArgumentError(
        "PullSendSession requires a positive uuid");
  }
  if (!host_buffer_provider) {
    return absl::InvalidArgumentError(
        "PullSendSession requires a non-empty ConstHostBufferProvider");
  }
  if (host_plan == nullptr) {
    return absl::InvalidArgumentError(
        "PullSendSession requires a non-null HostTransferPlan");
  }
  if (host_plan->role() != ::tpu_sync::proto::PLAN_ROLE_SEND) {
    return absl::InvalidArgumentError(
        absl::StrCat("PullSendSession requires PLAN_ROLE_SEND, got ",
                     ::tpu_sync::proto::PlanRole_Name(host_plan->role())));
  }
  if (host_plan->host_id() < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PullSendSession requires host_id >= 0, got ", host_plan->host_id()));
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<SelectedHostSendBundle> selected_bundles,
                        SelectHostPlanSendBundles(*host_plan, bundle_ids));

  const size_t pulls_per_batch =
      options.expected_pull_count > 0 ? options.expected_pull_count : 1;

  std::vector<PullSendSession::BatchSpec> batches;
  absl::flat_hash_map<WeightChunkBatchKey, PullSendSession::ServeEntry> entries;
  std::vector<uint64_t> active_bundle_ids;
  active_bundle_ids.reserve(selected_bundles.size());

  for (const SelectedHostSendBundle& bundle : selected_bundles) {
    bool bundle_has_ops = false;
    for (const ::tpu_sync::proto::TensorTransferPlan* tensor : bundle.tensors) {
      const uint64_t tensor_index =
          static_cast<uint64_t>(tensor->tensor_index());
      for (int op_idx = 0; op_idx < tensor->ops_size(); ++op_idx) {
        const ::tpu_sync::proto::CopyOp& op = tensor->ops(op_idx);
        if (op.src_host() != host_plan->host_id()) {
          continue;
        }
        if (op.src_local_shard_idx() < 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "PullSendSession tensor=", tensor_index, " op[", op_idx,
              "] src_local_shard_idx must be non-negative, got ",
              op.src_local_shard_idx()));
        }
        if (op.dst_targets().empty()) {
          return absl::InvalidArgumentError(
              absl::StrCat("PullSendSession tensor=", tensor_index, " op[",
                           op_idx, "] dst_targets must not be empty"));
        }
        ABSL_ASSIGN_OR_RETURN(
            absl::Span<const uint8_t> src_buf,
            host_buffer_provider(
                tensor_index, static_cast<uint32_t>(op.src_local_shard_idx())));
        for (int t = 0; t < op.dst_targets_size(); ++t) {
          const ::tpu_sync::proto::DstTarget& target = op.dst_targets(t);
          if (target.host() < 0 || target.local_shard_indices().empty() ||
              target.local_shard_indices(0) < 0) {
            return absl::InvalidArgumentError(absl::StrCat(
                "PullSendSession tensor=", tensor_index, " op[", op_idx,
                "] dst_targets[", t, "] has invalid host/local_shard_indices"));
          }
          const uint32_t dst_slot =
              static_cast<uint32_t>(target.local_shard_indices(0));
          const WeightChunkBatchKey key{
              .buffer_id = tensor_index,
              .shard_id = dst_slot,
              .chunk_batch_id = static_cast<uint64_t>(target.host()),
          };
          auto [it, inserted] =
              entries.emplace(key, PullSendSession::ServeEntry{
                                       .batch_idx = batches.size(),
                                       .expected_pulls = pulls_per_batch,
                                   });
          if (inserted) {
            batches.push_back(PullSendSession::BatchSpec{
                .tensor_index = tensor_index,
                .dst_slot = dst_slot,
                .dst_host = target.host(),
            });
          }
          batches[it->second.batch_idx].ops.push_back(PullSendSession::OpRef{
              .desc = &op.desc(),
              .src_buf = src_buf,
              .src_slot = op.src_local_shard_idx(),
          });
          bundle_has_ops = true;
        }
      }
    }
    if (bundle_has_ops) {
      active_bundle_ids.push_back(bundle.bundle_id);
    }
  }

  BundlesByController bundles_by_controller;
  if (!options.bundle_controllers.empty() && !active_bundle_ids.empty()) {
    if (options.control_pipe == nullptr ||
        options.control_pipe->client() == nullptr) {
      return absl::InvalidArgumentError(
          "PullSendSession requires a non-null control_pipe with a client "
          "when bundle controllers are configured");
    }
    if (options.publish_peer_endpoint.empty()) {
      return absl::InvalidArgumentError(
          "PullSendSession requires a non-empty publish_peer_endpoint when "
          "bundle controllers are configured");
    }
    for (uint64_t bundle_id : active_bundle_ids) {
      auto it = options.bundle_controllers.find(bundle_id);
      if (it == options.bundle_controllers.end() || it->second.empty()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "PullSendSession has no bundle_controllers entry for bundle_id=",
            bundle_id));
      }
      bundles_by_controller[it->second].push_back(bundle_id);
    }
  }

  if (batches.size() > std::numeric_limits<size_t>::max() / pulls_per_batch) {
    return absl::InvalidArgumentError(
        "PullSendSession total expected pulls overflows size_t");
  }
  const size_t total_expected = batches.size() * pulls_per_batch;

  ControlPipe* const control_pipe = options.control_pipe;
  std::string publish_peer_endpoint = std::move(options.publish_peer_endpoint);
  const std::chrono::steady_clock::time_point publish_deadline =
      options.publish_deadline;
  return std::make_shared<PullSendSession>(
      uuid, std::move(host_plan), std::move(batches), std::move(entries),
      total_expected, control_pipe, std::move(bundles_by_controller),
      std::move(publish_peer_endpoint), publish_deadline, std::move(options));
}

}  // namespace tpu_raiden::weight_sync

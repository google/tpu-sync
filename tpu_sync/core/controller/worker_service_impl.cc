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

#include "tpu_sync/core/controller/worker_service_impl.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "grpcpp/server_context.h"
#include "grpcpp/support/status.h"
#include "tpu_sync/common/trace.h"
#include "tpu_sync/core/host_memory_allocator.h"
#include "tpu_sync/core/kv_manager_holder.h"
#include "tpu_sync/core/raiden_transfer_endpoint.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/transfer_program_reshard.h"
#include "tpu_sync/kv_cache_offload/backends/backend.h"
#include "tpu_sync/proto/transfer_program.pb.h"
#include "tpu_sync/proto/worker_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/peer_endpoint.h"

namespace tpu_raiden {
namespace controller {

namespace {

bool IsD2H(::tpu_sync::rpc::MemoryType src_mem_type,
           ::tpu_sync::rpc::MemoryType dst_mem_type) {
  return src_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_HBM &&
         (dst_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_DRAM ||
          dst_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_UNSPECIFIED);
}

bool IsH2D(::tpu_sync::rpc::MemoryType src_mem_type,
           ::tpu_sync::rpc::MemoryType dst_mem_type) {
  return (src_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_DRAM ||
          src_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_UNSPECIFIED) &&
         dst_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_HBM;
}

bool IsH2H(::tpu_sync::rpc::MemoryType src_mem_type,
           ::tpu_sync::rpc::MemoryType dst_mem_type) {
  return src_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_DRAM &&
         dst_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_DRAM;
}

}  // namespace

WorkerServiceImpl::WorkerServiceImpl(
    std::shared_ptr<HostMemoryAllocator> allocator,
    KVManagerHolder transfer_manager)
    : allocator_(allocator ? std::move(allocator)
                           : std::make_shared<MallocHostMemoryAllocator>()),
      transfer_manager_(std::move(transfer_manager)) {}

grpc::Status WorkerServiceImpl::CreateBuffers(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::CreateBuffersRequest* request,
    ::tpu_sync::proto::CreateBuffersResponse* response) {
  absl::MutexLock lock(mutex_);
  for (const auto& spec : request->buffers()) {
    if (spec.num_shards() <= 0 || spec.size_bytes() <= 0) {
      response->set_success(false);
      response->set_message("num_shards and size_bytes must be positive");
      return grpc::Status::OK;
    }
    ::tpu_sync::proto::BufferProto sharded_buf;
    for (int32_t s = 0; s < spec.num_shards(); ++s) {
      auto alloc_or = allocator_->Allocate(spec.size_bytes());
      if (!alloc_or.ok()) {
        response->set_success(false);
        response->set_message(absl::StrCat("Failed to allocate memory: ",
                                           alloc_or.status().message()));
        return grpc::Status::OK;
      }
      BufferHandle handle = next_buffer_handle_++;
      buffers_[handle] = std::move(*alloc_or);
      sharded_buf.add_buffer_handles()->set_handle(handle);
    }
    *response->add_buffers() = std::move(sharded_buf);
  }
  response->set_success(true);
  response->set_message("Buffers created successfully");
  return grpc::Status::OK;
}

grpc::Status WorkerServiceImpl::DeleteBuffers(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::DeleteBuffersRequest* request,
    ::tpu_sync::proto::DeleteBuffersResponse* response) {
  absl::MutexLock lock(mutex_);
  for (const auto& sharded_buffer : request->sharded_buffers()) {
    if (sharded_buffer.buffer_handles().empty()) {
      response->set_success(false);
      response->set_message("BufferProto has no buffer_handles");
      return grpc::Status::OK;
    }
    for (const auto& handle_proto : sharded_buffer.buffer_handles()) {
      BufferHandle handle = handle_proto.handle();
      auto it = buffers_.find(handle);
      if (it == buffers_.end()) {
        response->set_success(false);
        response->set_message(
            absl::StrCat("Buffer not found for deletion: handle ", handle));
        return grpc::Status::OK;
      }
      buffers_.erase(it);
    }
  }
  response->set_success(true);
  response->set_message("Buffers deleted successfully");
  return grpc::Status::OK;
}

grpc::Status WorkerServiceImpl::TransferBuffers(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::TransferBuffersRequest* request,
    ::tpu_sync::proto::TransferBuffersResponse* response) {
  absl::MutexLock lock(mutex_);
  const auto& transfer = request->transfer();

  ::tpu_sync::rpc::MemoryType src_mem_type = transfer.src_mem_type();
  ::tpu_sync::rpc::MemoryType dst_mem_type = transfer.dst_mem_type();

  if (src_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_UNSPECIFIED &&
      transfer.src_buffers_size() > 0) {
    src_mem_type = transfer.src_buffers(0).memory_type();
  }
  if (dst_mem_type == ::tpu_sync::rpc::MEMORY_TYPE_UNSPECIFIED &&
      transfer.dst_buffers_size() > 0) {
    dst_mem_type = transfer.dst_buffers(0).memory_type();
  }

  bool is_d2h = IsD2H(src_mem_type, dst_mem_type);
  bool is_h2d = IsH2D(src_mem_type, dst_mem_type);
  bool is_h2h = IsH2H(src_mem_type, dst_mem_type);

  if (!is_d2h && !is_h2d && !is_h2h) {
    response->set_success(false);
    response->set_message(
        "Only D2H, H2D, and H2H (DRAM to DRAM) transfers are "
        "currently supported");
    return grpc::Status::OK;
  }
  if (is_h2h && transfer.copy_sizes_size() > 0) {
    for (int64_t size : transfer.copy_sizes()) {
      if (size != 1) {
        response->set_success(false);
        response->set_message(
            "H2H transfers only support copy size of 1 per segment");
        return grpc::Status::OK;
      }
    }
  }
  std::vector<int64_t> src_offsets;
  std::vector<int64_t> dst_offsets;

  if (transfer.src_offsets_size() > 0) {
    src_offsets.assign(transfer.src_offsets().begin(),
                       transfer.src_offsets().end());
    dst_offsets.assign(transfer.dst_offsets().begin(),
                       transfer.dst_offsets().end());
  } else if (transfer.src_buffers_size() > 0 &&
             transfer.src_buffers_size() == transfer.dst_buffers_size()) {
    src_offsets.reserve(transfer.src_buffers_size());
    for (const auto& src_buf : transfer.src_buffers()) {
      if (!src_buf.has_index() || src_buf.index() < 0) {
        response->set_success(false);
        response->set_message("BufferProto missing valid index");
        return grpc::Status::OK;
      }
      src_offsets.push_back(src_buf.index());
    }
    dst_offsets.reserve(transfer.dst_buffers_size());
    for (const auto& dst_buf : transfer.dst_buffers()) {
      if (!dst_buf.has_index() || dst_buf.index() < 0) {
        response->set_success(false);
        response->set_message("BufferProto missing valid index");
        return grpc::Status::OK;
      }
      dst_offsets.push_back(dst_buf.index());
    }
  }

  if (src_offsets.empty() || src_offsets.size() != dst_offsets.size()) {
    response->set_success(false);
    response->set_message(
        "Source and destination offsets must have the same non-zero length");
    return grpc::Status::OK;
  }
  if (transfer.copy_sizes_size() > 0 &&
      transfer.copy_sizes_size() != src_offsets.size()) {
    response->set_success(false);
    response->set_message(
        "copy_sizes, if provided, must match the length of src_offsets");
    return grpc::Status::OK;
  }

  RAIDEN_TRACE_FN("WorkerService::StartTransfer", [&]() {
    return absl::StrCat("is_d2h=", is_d2h, " is_h2d=", is_h2d,
                        " is_h2h=", is_h2h, " segments=", src_offsets.size());
  });

  if (!transfer_manager_) {
    response->set_success(false);
    response->set_message(
        "Transfer manager is not configured on WorkerService");
    return grpc::Status::OK;
  }

  std::vector<int64_t> copy_sizes;
  if (transfer.copy_sizes_size() > 0) {
    copy_sizes.assign(transfer.copy_sizes().begin(),
                      transfer.copy_sizes().end());
  } else {
    copy_sizes.assign(src_offsets.size(), 1);
  }

  // Host staging (bridge) offsets for 2-stage remote transfers -- the middle
  // hop of the data flow. Required for remote H2D read/write and remote D2H
  // write; the transfer manager rejects those transfers when it is missing.
  std::vector<int64_t> staging_host_offsets;
  staging_host_offsets.reserve(transfer.staging_host_buffers_size());
  for (const auto& buf : transfer.staging_host_buffers()) {
    staging_host_offsets.push_back(buf.index());
  }

  std::vector<RaidenTransferEndpoint> dst_remote_descriptors;
  if (transfer.dst_buffers_size() > 0 &&
      transfer.dst_buffers(0).remote_descriptors_size() > 0) {
    dst_remote_descriptors.reserve(
        transfer.dst_buffers(0).remote_descriptors_size());
    for (const auto& ep_proto : transfer.dst_buffers(0).remote_descriptors()) {
      dst_remote_descriptors.push_back(
          RaidenTransferEndpoint::FromProto(ep_proto));
    }
  }

  std::vector<RaidenTransferEndpoint> src_remote_descriptors;
  if (transfer.src_buffers_size() > 0 &&
      transfer.src_buffers(0).remote_descriptors_size() > 0) {
    src_remote_descriptors.reserve(
        transfer.src_buffers(0).remote_descriptors_size());
    for (const auto& ep_proto : transfer.src_buffers(0).remote_descriptors()) {
      src_remote_descriptors.push_back(
          RaidenTransferEndpoint::FromProto(ep_proto));
    }
  }

  absl::StatusOr<raiden::PjRtCopyFuture> future_or;
  if (is_d2h) {
    if (transfer.src_buffers_size() > 0 &&
        !transfer.src_buffers(0).remote_address().empty()) {
      std::string src_peer = transfer.src_buffers(0).remote_address();
      future_or = transfer_manager_.D2hRead(src_peer, src_offsets, dst_offsets,
                                            copy_sizes);
    } else if (transfer.dst_buffers_size() > 0 &&
               !transfer.dst_buffers(0).remote_address().empty()) {
      // Flow order: local device src -> local host staging -> remote host dst.
      // remote_address is a socket data endpoint only, so the explicit push
      // uses the socket backend.
      future_or = transfer_manager_.D2hWrite(
          transport::PeerEndpoint(transfer.dst_buffers(0).remote_address()),
          src_offsets, staging_host_offsets, dst_offsets, copy_sizes);
    } else {
      future_or = transfer_manager_.D2h(src_offsets, dst_offsets, copy_sizes);
    }
  } else if (is_h2d) {
    if (!src_remote_descriptors.empty()) {
      // Receiver-initiated pull: remote host src -> local host staging ->
      // local device dst, with per-shard endpoint routing.
      future_or = transfer_manager_.H2dRead(src_remote_descriptors, src_offsets,
                                            staging_host_offsets, dst_offsets,
                                            copy_sizes);
    } else if (transfer.src_buffers_size() > 0 &&
               !transfer.src_buffers(0).remote_address().empty()) {
      // Flow order: remote host src -> local host staging -> local device dst.
      future_or = transfer_manager_.H2dRead(
          transport::PeerEndpoint(transfer.src_buffers(0).remote_address()),
          src_offsets, staging_host_offsets, dst_offsets, copy_sizes);
    } else if (transfer.dst_buffers_size() > 0 &&
               !transfer.dst_buffers(0).remote_address().empty()) {
      // Flow order: local host src -> remote host staging -> remote device dst.
      future_or = transfer_manager_.H2dWrite(
          transport::PeerEndpoint(transfer.dst_buffers(0).remote_address()),
          src_offsets, staging_host_offsets, dst_offsets, copy_sizes);
    } else {
      future_or = transfer_manager_.H2d(src_offsets, dst_offsets, copy_sizes);
    }
  } else if (!src_remote_descriptors.empty()) {
    future_or = transfer_manager_.H2hRead(src_remote_descriptors, src_offsets,
                                          dst_offsets);
  } else if (!dst_remote_descriptors.empty()) {
    future_or = transfer_manager_.H2hWrite(dst_remote_descriptors, src_offsets,
                                           dst_offsets);
  } else if (transfer.src_buffers_size() > 0 &&
             !transfer.src_buffers(0).remote_address().empty()) {
    future_or = transfer_manager_.H2hRead(
        transport::PeerEndpoint(transfer.src_buffers(0).remote_address()),
        src_offsets, dst_offsets);
  } else if (transfer.dst_buffers_size() > 0 &&
             !transfer.dst_buffers(0).remote_address().empty()) {
    future_or = transfer_manager_.H2hWrite(
        transport::PeerEndpoint(transfer.dst_buffers(0).remote_address()),
        src_offsets, dst_offsets);
  } else {
    response->set_success(false);
    response->set_message("Peer address must be provided for H2H transfers");
    return grpc::Status::OK;
  }
  if (!future_or.ok()) {
    response->set_success(false);
    response->set_message(absl::StrCat(
        is_d2h ? "D2H" : (is_h2d ? "H2D" : "H2H"),
        " transfer dispatch failed: ", future_or.status().message()));
    return grpc::Status::OK;
  }
  absl::Status status = future_or->Await();
  if (!status.ok()) {
    response->set_success(false);
    response->set_message(
        absl::StrCat("Transfer execution failed: ", status.message()));
    return grpc::Status::OK;
  }
  response->set_success(true);
  response->set_message("Buffers transferred successfully");
  return grpc::Status::OK;
}

grpc::Status WorkerServiceImpl::TransferBackendBuffers(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::TransferBackendBuffersRequest* request,
    ::tpu_sync::proto::TransferBackendBuffersResponse* response) {
  absl::MutexLock lock(mutex_);

  if (!transfer_manager_) {
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kFailedPrecondition));
    response->set_message(
        "Transfer manager is not configured on WorkerService");
    return grpc::Status::OK;
  }

  if (request->backend_specs_size() != 1) {
    LOG(ERROR) << "[Worker] TransferBackendBuffers received "
               << request->backend_specs_size() << " backend_specs";
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kInvalidArgument));
    response->set_message(absl::StrCat(
        "TransferBackendBuffers requires exactly 1 backend_spec, got ",
        request->backend_specs_size()));
    return grpc::Status::OK;
  }
  const ::tpu_sync::proto::BackendTransferSpec& spec =
      request->backend_specs(0);

  const int num_blocks = request->block_hashes_size();
  if (num_blocks == 0) {
    LOG(ERROR) << "[Worker] Backend transfer request contains 0 block hashes";
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kInvalidArgument));
    response->set_message(
        "Backend transfer request must specify at least one block hash");
    return grpc::Status::OK;
  }

  // block_hashes, hbm_block_ids and host_block_ids are parallel by contract;
  // entry i describes exactly one block. The equivalent check used to live in
  // RaidenController::BuildTransferBuffersRequest, which this RPC bypasses
  // entirely, so it is enforced server-side here instead.
  // Direct storage allows empty host_block_ids (required on RECALL).
  const bool use_direct_storage = spec.use_direct_storage();
  if (request->hbm_block_ids_size() != num_blocks ||
      (request->host_block_ids_size() != num_blocks &&
       !(use_direct_storage && request->host_block_ids().empty()))) {
    LOG(ERROR) << "[Worker] Block id count mismatch: hbm_block_ids ("
               << request->hbm_block_ids_size() << "), host_block_ids ("
               << request->host_block_ids_size() << "), block_hashes ("
               << num_blocks << ")";
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kInvalidArgument));
    response->set_message(absl::StrCat(
        "Mismatch between block id count (hbm: ", request->hbm_block_ids_size(),
        ", host: ", request->host_block_ids_size(),
        ") and block_hashes count (", num_blocks, ")"));
    return grpc::Status::OK;
  }

  const std::string backend_name = spec.name();
  std::shared_ptr<kv_cache::backends::KVBackend> driver =
      transfer_manager_.GetKVBackend(backend_name);
  if (!driver) {
    LOG(ERROR) << "[Worker] No backend registered for backend_name: "
               << backend_name;
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kFailedPrecondition));
    response->set_message(
        absl::StrCat("No backend registered for backend_name: ", backend_name));
    return grpc::Status::OK;
  }

  if (use_direct_storage && !driver->SupportsDirectStorage()) {
    LOG(ERROR) << "[Worker] Backend '" << backend_name
               << "' does not support direct storage transfers";
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kInvalidArgument));
    response->set_message(
        absl::StrCat("Backend '", backend_name,
                     "' does not support direct storage transfers"));
    return grpc::Status::OK;
  }

  if (!driver->mapper()) {
    LOG(ERROR) << "[Worker] Backend driver '" << backend_name
               << "' has no mapper configured";
    response->set_success(false);
    response->set_error_code(
        static_cast<int32_t>(absl::StatusCode::kFailedPrecondition));
    response->set_message(absl::StrCat("Backend driver '", backend_name,
                                       "' has no mapper configured"));
    return grpc::Status::OK;
  }

  std::vector<kv_cache::backends::BlockKey> block_keys;
  block_keys.reserve(num_blocks);
  for (const auto& hash : request->block_hashes()) {
    absl::StatusOr<kv_cache::backends::BlockKey> key =
        driver->mapper()->MapKey(hash);
    if (!key.ok()) {
      LOG(ERROR) << "[Worker] Failed to map block hash for backend '"
                 << backend_name << "': " << key.status();
      response->set_success(false);
      response->set_error_code(static_cast<int32_t>(key.status().code()));
      response->set_message(
          absl::StrCat("Failed to map block hash: ", key.status().message()));
      return grpc::Status::OK;
    }
    block_keys.push_back(*std::move(key));
  }

  std::vector<int64_t> hbm_ids(request->hbm_block_ids().begin(),
                               request->hbm_block_ids().end());
  std::vector<int64_t> host_ids(request->host_block_ids().begin(),
                                request->host_block_ids().end());

  if (use_direct_storage) {
    absl::Status status;
    switch (request->direction()) {
      case ::tpu_sync::proto::TRANSFER_DIR_OFFLOAD: {
        // Dispatch direct `HBM -> Storage` first and, when `host_ids` is also
        // present (standard `KVCacheStore::Save`), fan out `HBM -> Host DRAM`
        // in parallel before awaiting both futures.
        absl::StatusOr<raiden::PjRtCopyFuture> direct_future =
            transfer_manager_.DirectWriteToBackend(
                block_keys, /*src_device_block_ids=*/hbm_ids);
        if (!direct_future.ok()) {
          status = direct_future.status();
        } else if (host_ids.empty()) {
          status = direct_future->Await();
        } else {
          const std::vector<int64_t> copy_sizes(num_blocks, 1);
          absl::StatusOr<raiden::PjRtCopyFuture> d2h_future =
              transfer_manager_.D2h(hbm_ids, host_ids, copy_sizes);
          if (!d2h_future.ok()) {
            direct_future->Await().IgnoreError();
            status = d2h_future.status();
          } else {
            absl::Status direct_status = direct_future->Await();
            absl::Status d2h_status = d2h_future->Await();
            status = !direct_status.ok() ? direct_status : d2h_status;
          }
        }
        break;
      }
      case ::tpu_sync::proto::TRANSFER_DIR_RECALL: {
        if (!host_ids.empty()) {
          status = absl::InvalidArgumentError(
              "Direct storage RECALL requires empty host_block_ids");
          break;
        }
        absl::StatusOr<raiden::PjRtCopyFuture> direct_future =
            transfer_manager_.DirectReadFromBackend(
                block_keys, /*dst_device_block_ids=*/hbm_ids);
        status = !direct_future.ok() ? direct_future.status()
                                     : direct_future->Await();
        break;
      }
      default:
        status = absl::InvalidArgumentError(absl::StrCat(
            "Unsupported transfer direction: ", request->direction()));
        break;
    }
    if (!status.ok()) {
      LOG(ERROR) << "[Worker] Direct backend transfer failed: " << status;
      response->set_success(false);
      response->set_error_code(static_cast<int32_t>(status.code()));
      response->set_message(status.message());
      return grpc::Status::OK;
    }
    response->set_success(true);
    response->set_message("SUCCESS");
    return grpc::Status::OK;
  }

  // The id vectors FLIP ORDER between the two directions, and both parameters
  // are std::vector<int64_t> -- passing (hbm_ids, host_ids) to both compiles
  // cleanly and silently corrupts RECALL. The named-argument comments below
  // are load-bearing; do not drop them.
  absl::StatusOr<raiden::PjRtCopyFuture> copy_future;
  switch (request->direction()) {
    case ::tpu_sync::proto::TRANSFER_DIR_OFFLOAD: {
      // OFFLOAD: src = Device HBM, dst = Host DRAM staging.
      copy_future = transfer_manager_.D2hWriteToBackend(
          driver, block_keys, /*src_device_block_ids=*/hbm_ids,
          /*dst_host_block_ids=*/host_ids);
      break;
    }

    case ::tpu_sync::proto::TRANSFER_DIR_RECALL: {
      // RECALL: src = Host DRAM staging, dst = Device HBM.
      copy_future = transfer_manager_.H2dReadFromBackend(
          driver, block_keys, /*src_host_block_ids=*/host_ids,
          /*dst_device_block_ids=*/hbm_ids);
      break;
    }

    default:
      response->set_success(false);
      response->set_error_code(
          static_cast<int32_t>(absl::StatusCode::kInvalidArgument));
      response->set_message(absl::StrCat("Unsupported transfer direction: ",
                                         request->direction()));
      return grpc::Status::OK;
  }

  if (!copy_future.ok()) {
    LOG(ERROR) << "[Worker] Backend transfer dispatch failed: "
               << copy_future.status();
    response->set_success(false);
    response->set_error_code(static_cast<int32_t>(copy_future.status().code()));
    response->set_message(copy_future.status().message());
    return grpc::Status::OK;
  }

  absl::Status status = copy_future.value().Await();
  if (!status.ok()) {
    LOG(ERROR) << "[Worker] Pipelined backend transfer failed: " << status;
    response->set_success(false);
    response->set_error_code(static_cast<int32_t>(status.code()));
    response->set_message(status.message());
    return grpc::Status::OK;
  }

  response->set_success(true);
  response->set_message("SUCCESS");
  return grpc::Status::OK;
}

absl::StatusOr<HostBufferAllocation> WorkerServiceImpl::GetBuffer(
    BufferHandle handle) const {
  absl::MutexLock lock(mutex_);
  auto it = buffers_.find(handle);
  if (it == buffers_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Buffer not found: handle ", handle));
  }
  return it->second;
}

size_t WorkerServiceImpl::GetBufferCount() const {
  absl::MutexLock lock(mutex_);
  return buffers_.size();
}

grpc::Status WorkerServiceImpl::SubmitTransferProgram(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::TransferProgramRequest* request,
    ::tpu_sync::proto::TransferProgramResponse* response) {
  RAIDEN_TRACE("WorkerService::SubmitTransferProgram");
  // Class rejection is a dispatch failure, not an admission verdict: the
  // dormant contract classes and malformed programs fail loudly at the gRPC
  // layer so nothing mistakes them for an executed-and-failed transfer.
  absl::StatusOr<core::ReshardLoweringClass> lowering_class =
      core::NormalizeReshardProgram(*request);
  if (!lowering_class.ok()) {
    grpc::StatusCode code =
        lowering_class.status().code() == absl::StatusCode::kUnimplemented
            ? grpc::StatusCode::UNIMPLEMENTED
            : grpc::StatusCode::INVALID_ARGUMENT;
    return grpc::Status(code,
                        std::string(lowering_class.status().message()));
  }

  absl::StatusOr<::tpu_sync::rpc::StartTransferRequest> lowered =
      core::LowerToStartTransfer(*request);
  if (!lowered.ok()) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                        std::string(lowered.status().message()));
  }

  // From here down the semantics are the framed door's: run the same pool
  // executor op the listener would, and carry its verdict in-band.
  absl::MutexLock lock(mutex_);
  if (transfer_manager_ == nullptr) {
    response->set_success(false);
    response->set_message("Transfer manager is not initialized");
    return grpc::Status::OK;
  }

  absl::Status status;
  if (*lowering_class == core::ReshardLoweringClass::kPoolReshardSender) {
    const std::vector<int64_t> src_block_ids =
        core::DeriveSenderSourceBlockIds(*lowered);
    status = transfer_manager_.PoolReshardPush(*lowered, src_block_ids,
                                               lowered->parallelism());
  } else {
    const std::vector<int64_t> chip_block_ids =
        core::DeriveArmChipBlockIds(*lowered);
    status = transfer_manager_.PoolReshardRegisterRecv(*lowered,
                                                       chip_block_ids);
  }

  response->set_success(status.ok());
  response->set_message(status.ok() ? "SUCCESS"
                                    : std::string(status.message()));
  return grpc::Status::OK;
}

grpc::Status WorkerServiceImpl::PollTransfer(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::PollTransferRequest* request,
    ::tpu_sync::proto::PollTransferResponse* response) {
  return grpc::Status(grpc::StatusCode::UNIMPLEMENTED,
                      "PollTransfer is not implemented; transfer completion "
                      "uses the existing connector polling path");
}

grpc::Status WorkerServiceImpl::AbortTransfer(
    grpc::ServerContext* context,
    const ::tpu_sync::proto::AbortTransferRequest* request,
    ::tpu_sync::proto::AbortTransferResponse* response) {
  return grpc::Status(grpc::StatusCode::UNIMPLEMENTED,
                      "AbortTransfer is not implemented");
}

}  // namespace controller
}  // namespace tpu_raiden

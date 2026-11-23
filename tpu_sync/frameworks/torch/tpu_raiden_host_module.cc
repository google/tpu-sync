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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/frameworks/torch/pool_layout_nanobind.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/block_transport.h"
#include "tpu_sync/transport/peer_endpoint.h"

namespace nb = nanobind;

namespace tpu_raiden {
namespace {

// Test/library role configuration of KVCacheManagerWithTransfer; not part of
// the TPU serving path (scaffolding ledger A.4 classification; exported to
// the third-party raiden library surface, 539d7ea).
class HostKVCacheManager : public KVCacheManagerWithTransfer {
 public:
  HostKVCacheManager(size_t num_layers, size_t num_shards,
                     size_t slice_byte_size, int64_t node_id,
                     std::optional<int> local_port,
                     std::optional<int> host_blocks_to_allocate,
                     int parallelism)
      : KVCacheManagerWithTransfer(
            num_layers, num_shards, slice_byte_size, local_port,
            host_blocks_to_allocate, parallelism, node_id,
            /*local_control_port=*/-1,
            /*max_blocks=*/host_blocks_to_allocate.value_or(0),
            /*num_slots=*/0, /*timeout_s=*/120.0) {}

  std::string transfer_address() const {
    std::optional<int> port = base_->local_port();
    if (!port.has_value()) return "";
    return transport::FormatIpPort(base_->local_ip(), *port);
  }

  std::string peregrine_transfer_address() const {
    const int port = base_->peregrine_local_port();
    if (port <= 0) return "";
    return transport::FormatIpPort(base_->local_ip(), port);
  }

  absl::Status PushRegisteredPlan(uint64_t uuid,
                                  const transport::PeerEndpoint& peer,
                                  const std::vector<int>& src_block_ids,
                                  const std::vector<int>& dst_block_ids,
                                  int layer_idx, int parallelism) {
    if (peer.data.empty()) {
      return absl::InvalidArgumentError("peer must not be empty");
    }
    if (src_block_ids.empty()) {
      return absl::InvalidArgumentError("src_block_ids must not be empty");
    }
    if (src_block_ids.size() != dst_block_ids.size()) {
      return absl::InvalidArgumentError(
          "src_block_ids and dst_block_ids must have the same length");
    }
    tpu_raiden::transport::BlockTransport* transport =
        base_->InitTransportServer();
    if (!transport) {
      return absl::FailedPreconditionError("Transport server is not running");
    }
    return transport
        ->AsyncPush({peer}, src_block_ids, dst_block_ids, parallelism,
                    tpu_raiden::transport::MajorOrder::kLayerMajor, uuid,
                    layer_idx)
        .Await()
        .status();
  }

  absl::StatusOr<std::string> ReadBlockBytes(size_t layer_idx, int block_id,
                                             size_t shard_idx = 0) {
    if (block_id < 0) {
      return absl::InvalidArgumentError("block_id must be non-negative");
    }
    const size_t block_bytes = base_->block_bytes(layer_idx);
    ABSL_ASSIGN_OR_RETURN(
        absl::Span<const uint8_t> host_buffer,
        std::as_const(*base_).GetHostBuffer(layer_idx, shard_idx));
    const size_t host_size = host_buffer.size();
    const size_t block = static_cast<size_t>(block_id);
    if (block_bytes == 0 || block > host_size / block_bytes ||
        host_size - block * block_bytes < block_bytes) {
      return absl::OutOfRangeError("block range exceeds host buffer");
    }
    const char* ptr =
        reinterpret_cast<const char*>(host_buffer.data() + block * block_bytes);
    return std::string(ptr, block_bytes);
  }

  absl::Status WriteBlockBytes(size_t layer_idx, int block_id,
                               absl::string_view payload,
                               size_t shard_idx = 0) {
    if (block_id < 0) {
      return absl::InvalidArgumentError("block_id must be non-negative");
    }
    const size_t block_bytes = base_->block_bytes(layer_idx);
    if (payload.size() != block_bytes) {
      return absl::InvalidArgumentError(
          absl::StrCat("payload size must equal block size: got ",
                       payload.size(), ", expected ", block_bytes));
    }
    ABSL_ASSIGN_OR_RETURN(absl::Span<uint8_t> host_buffer,
                          base_->GetHostBuffer(layer_idx, shard_idx));
    const size_t host_size = host_buffer.size();
    const size_t block = static_cast<size_t>(block_id);
    if (block_bytes == 0 || block > host_size / block_bytes ||
        host_size - block * block_bytes < block_bytes) {
      return absl::OutOfRangeError("block range exceeds host buffer");
    }
    std::memcpy(host_buffer.data() + block * block_bytes, payload.data(),
                block_bytes);
    return absl::OkStatus();
  }
};

// Distinct C++ wrapper so the host and torch extension modules can each
// register a Python RaidenFuture without colliding in nanobind's global type
// registry when both modules are imported in one process.
struct HostRaidenFuture {
  explicit HostRaidenFuture(raiden::PjRtCopyFuture value)
      : future(std::move(value)) {}

  absl::Status Await() { return future.Await(); }
  bool IsReady() const { return future.IsReady(); }
  absl::Status PollError() { return future.PollError(); }

  raiden::PjRtCopyFuture future;
};

void ThrowIfError(const absl::Status& status, absl::string_view context) {
  if (!status.ok()) {
    throw std::runtime_error(absl::StrCat(context, ": ", status.message()));
  }
}

}  // namespace

NB_MODULE(_tpu_raiden_host, m) {
  nb::class_<HostRaidenFuture>(m, "RaidenFuture")
      .def("Await",
           [](HostRaidenFuture& self) {
             nb::gil_scoped_release release;
             ThrowIfError(self.Await(), "Async copy failed");
           })
      .def("wait",
           [](HostRaidenFuture& self) {
             nb::gil_scoped_release release;
             ThrowIfError(self.Await(), "Async copy failed");
           })
      .def("IsReady", &HostRaidenFuture::IsReady)
      .def("is_ready", &HostRaidenFuture::IsReady)
      .def("ok", [](HostRaidenFuture& self) { return self.PollError().ok(); })
      .def("error_message", [](HostRaidenFuture& self) {
        absl::Status status = self.PollError();
        return status.ok() ? std::string() : std::string(status.message());
      });

  auto manager_cls = nb::class_<HostKVCacheManager>(m, "KVCacheManager");
  manager_cls
      .def(nb::init<size_t, size_t, size_t, int64_t, std::optional<int>,
                    std::optional<int>, int>(),
           nb::arg("num_layers"), nb::arg("num_shards"),
           nb::arg("slice_byte_size"), nb::arg("node_id"),
           nb::arg("local_port") = nb::none(),
           nb::arg("host_blocks_to_allocate") = nb::none(),
           nb::arg("parallelism") = 1)
      .def("node_id", &HostKVCacheManager::node_id)
      .def_prop_ro("local_port",
                   [](const HostKVCacheManager& self) {
                     return self.base()->local_port();
                   })
      .def_prop_ro("num_layers",
                   [](const HostKVCacheManager& self) {
                     return self.base()->num_layers();
                   })
      .def_prop_ro("num_shards",
                   [](const HostKVCacheManager& self) {
                     return self.base()->num_shards();
                   })
      .def_prop_ro("slice_byte_size",
                   [](const HostKVCacheManager& self) {
                     return self.base()->slice_byte_size();
                   })
      .def_prop_ro("num_block_arrays",
                   [](const HostKVCacheManager& self) {
                     return self.base()->num_block_arrays();
                   })
      .def(
          "block_bytes",
          [](const HostKVCacheManager& self, size_t block_array_idx) {
            return self.base()->block_bytes(block_array_idx);
          },
          nb::arg("block_array_idx"))
      .def_prop_ro("transfer_address", &HostKVCacheManager::transfer_address)
      .def_prop_ro("peregrine_transfer_address",
                   &HostKVCacheManager::peregrine_transfer_address)
      .def(
          "map_shared_memory",
          [](HostKVCacheManager& self, uintptr_t mapped_address,
             size_t pool_size_bytes, std::optional<size_t> page_nbytes) {
            ThrowIfError(self.base()->MapSharedMemory(
                             reinterpret_cast<void*>(mapped_address),
                             pool_size_bytes, page_nbytes),
                         "KVCacheManager map_shared_memory failed");
          },
          nb::arg("mapped_address"), nb::arg("pool_size_bytes"),
          nb::arg("page_nbytes") = nb::none())
      .def("unmap_shared_memory",
           [](HostKVCacheManager& self) {
             ThrowIfError(self.base()->UnmapSharedMemory(),
                          "KVCacheManager unmap_shared_memory failed");
           })
      .def_prop_ro("is_shared_memory_mapped",
                   [](const HostKVCacheManager& self) {
                     return self.base()->is_shared_memory_mapped();
                   })
      .def("get_local_endpoints",
           [](const HostKVCacheManager& self) {
             auto eps = self.get_local_endpoints();
             nb::list py_eps;
             for (const auto& ep : eps) {
               nb::dict d;
               d["endpoint"] = ep.endpoint;
               d["shards"] = ep.shards;
               d["peregrine_endpoint"] = ep.peregrine_endpoint;
               py_eps.append(d);
             }
             return py_eps;
           })
      .def(
          "register_active_plan",
          [](HostKVCacheManager& self, uint64_t uuid,
             const nb::bytes& request_bytes, bool is_sender) {
            tpu_sync::rpc::StartTransferRequest request;
            if (!request.ParseFromArray(request_bytes.c_str(),
                                        request_bytes.size())) {
              throw std::runtime_error(
                  "KVCacheManager register_active_plan failed: invalid "
                  "StartTransferRequest bytes");
            }
            ThrowIfError(self.RegisterActivePlan(uuid, request, is_sender),
                         "KVCacheManager register_active_plan failed");
          },
          nb::arg("uuid"), nb::arg("request_bytes"), nb::arg("is_sender"))
      .def(
          "receiver_addrs",
          [](const HostKVCacheManager& self, uint64_t uuid) {
            tpu_sync::rpc::ReceiverAddrsProto addrs;
            std::vector<tpu_sync::rpc::PoolHostAddrsProto> layers =
                self.base()->LayerHostAddrs(uuid);
            for (size_t l = 0; l < layers.size(); ++l) {
              (*addrs.mutable_pools())[l] = std::move(layers[l]);
            }
            std::string bytes = addrs.SerializeAsString();
            return nb::bytes(bytes.data(), bytes.size());
          },
          nb::arg("uuid"))
      .def(
          "unregister_active_plan",
          [](HostKVCacheManager& self, uint64_t uuid) {
            absl::Status status = self.UnregisterActivePlan(uuid);
            // A plan that already settled is gone; unregistering it again is
            // a no-op rather than an error.
            if (absl::IsNotFound(status)) return;
            ThrowIfError(status,
                         "KVCacheManager unregister_active_plan failed");
          },
          nb::arg("uuid"))
      .def(
          "cancel_receive",
          [](HostKVCacheManager& self, uint64_t uuid) {
            absl::StatusOr<bool> settled =
                self.CancelReceiveAndCheckSettled(uuid);
            ThrowIfError(settled.status(),
                         "KVCacheManager cancel_receive failed");
            return *settled;
          },
          nb::arg("uuid"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "is_receive_settled",
          [](const HostKVCacheManager& self, uint64_t uuid) {
            return self.IsReceiveSettled(uuid);
          },
          nb::arg("uuid"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "cancel_send",
          [](HostKVCacheManager& self, uint64_t uuid) {
            absl::StatusOr<bool> settled = self.CancelSendAndCheckSettled(uuid);
            ThrowIfError(settled.status(), "KVCacheManager cancel_send failed");
            return *settled;
          },
          nb::arg("uuid"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "is_send_settled",
          [](const HostKVCacheManager& self, uint64_t uuid) {
            return self.IsSendSettled(uuid);
          },
          nb::arg("uuid"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "push_registered_plan",
          [](HostKVCacheManager& self, uint64_t uuid, const std::string& peer,
             const std::vector<int>& src_block_ids,
             const std::vector<int>& dst_block_ids, int layer_idx,
             int parallelism, const std::string& peregrine_endpoint) {
            ThrowIfError(
                self.PushRegisteredPlan(
                    uuid, transport::PeerEndpoint(peer, peregrine_endpoint),
                    src_block_ids, dst_block_ids, layer_idx, parallelism),
                "KVCacheManager push_registered_plan failed");
          },
          nb::arg("uuid"), nb::arg("peer"), nb::arg("src_block_ids"),
          nb::arg("dst_block_ids"), nb::arg("layer_idx") = -1,
          nb::arg("parallelism") = 1, nb::arg("peregrine_endpoint") = "",
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "read_block_bytes",
          [](HostKVCacheManager& self, size_t layer_idx, int block_id) {
            auto status_or = self.ReadBlockBytes(layer_idx, block_id);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  absl::StrCat("KVCacheManager read_block_bytes failed: ",
                               status_or.status().message()));
            }
            const std::string& data = status_or.value();
            return nb::bytes(data.data(), data.size());
          },
          nb::arg("layer_idx"), nb::arg("block_id"))
      .def(
          "write_block_bytes",
          [](HostKVCacheManager& self, size_t layer_idx, int block_id,
             const nb::bytes& payload) {
            std::string payload_str(payload.c_str(), payload.size());
            ThrowIfError(self.WriteBlockBytes(layer_idx, block_id, payload_str),
                         "KVCacheManager write_block_bytes failed");
          },
          nb::arg("layer_idx"), nb::arg("block_id"), nb::arg("payload"));
  tpu_raiden::torch_bindings::BindPoolApi<HostRaidenFuture>(manager_cls);
  manager_cls.attr("SUPPORTS_CANCEL_RECEIVE") = true;
  manager_cls.attr("SUPPORTS_CANCEL_SEND") = true;
  m.attr("SUPPORTS_CANCEL_RECEIVE") = true;
  m.attr("SUPPORTS_CANCEL_SEND") = true;
}

}  // namespace tpu_raiden

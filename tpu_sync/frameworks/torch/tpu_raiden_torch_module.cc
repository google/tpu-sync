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
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/operators.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/pair.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/tuple.h"
#include "nanobind/stl/unique_ptr.h"
#include "nanobind/stl/vector.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/status_casters.h"
#include "tpu_sync/core/raiden_future.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/fault_injection/fault_injection_bindings.h"
#include "tpu_sync/frameworks/torch/kv_cache_manager.h"
#include "tpu_sync/frameworks/torch/pool_layout_nanobind.h"
#include "tpu_sync/frameworks/torch/torch_nanobind_utils.h"
#include "tpu_sync/frameworks/torch/torch_raw_transfer_bindings.h"
#include "tpu_sync/frameworks/torch/weight_synchronizer.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"
#include "tpu_sync/kv_cache/reshard/reshard_client.h"
#include "tpu_sync/kv_cache_offload/backends/backend.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store_backend_factory.h"
#include "tpu_sync/kv_cache_offload/kv_cache_store_wrapper.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/solutions/mooncake/mooncake_provider.h"
#include "tpu_sync/solutions/mooncake/torch/mooncake_provider_bindings.h"
#include "tpu_sync/telemetry/python/telemetry_binding.h"
#include "tpu_sync/transport/peer_endpoint.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace nb = nanobind;

using ::tpu_raiden::torch::KVCacheManager;
using ::tpu_raiden::torch::WeightSynchronizer;

namespace tpu_raiden {
namespace kv_cache {
namespace {

std::vector<std::string> ToStdStringVector(
    const std::vector<nb::bytes>& bytes_vec) {
  std::vector<std::string> str_vec;
  str_vec.reserve(bytes_vec.size());
  for (const auto& b : bytes_vec) {
    str_vec.push_back(std::string(b.c_str(), b.size()));
  }
  return str_vec;
}

}  // namespace

// C++-owned reshard client behind the facade-compatible api/torch shim. The
// shim normalizes Python objects to plain tuples / dicts (private contract);
// every encoding decision lives in reshard::ReshardClient. Conversions run
// with the GIL; transport I/O releases it.
namespace reshardpb2 {

namespace nb = nanobind;

using UnitTuple = std::tuple<std::string, std::string, std::string, int32_t>;

tpu_raiden::kv_cache::RaidenId UnitOf(const UnitTuple& t) {
  tpu_raiden::kv_cache::RaidenId unit;
  unit.job_name = std::get<0>(t);
  unit.job_replica_id = std::get<1>(t);
  unit.data_name = std::get<2>(t);
  unit.data_replica_idx = std::get<3>(t);
  return unit;
}

int64_t DictInt(nb::dict d, const char* key, int64_t fallback) {
  if (!d.contains(key)) return fallback;
  return nb::cast<int64_t>(d[key]);
}

std::string DictStr(nb::dict d, const char* key, const char* fallback) {
  if (!d.contains(key)) return fallback;
  return nb::cast<std::string>(d[key]);
}

std::vector<reshard::ClientPoolSpec> ManifestOf(nb::handle sequence) {
  std::vector<reshard::ClientPoolSpec> out;
  for (nb::handle item : sequence) {
    nb::dict d = nb::cast<nb::dict>(item);
    reshard::ClientPoolSpec pool;
    pool.tag = DictStr(d, "tag", "");
    pool.storage_index = DictInt(d, "storage_index", 0);
    pool.base_offset_bytes = DictInt(d, "base_offset_bytes", 0);
    pool.block_stride_bytes = DictInt(d, "block_stride_bytes", 0);
    pool.num_blocks = DictInt(d, "num_blocks", 0);
    pool.dtype_tag = DictStr(d, "dtype_tag", "");
    if (d.contains("regions")) {
      for (nb::handle region_item : d["regions"]) {
        nb::dict r = nb::cast<nb::dict>(region_item);
        reshard::ClientPoolRegion region;
        region.name = DictStr(r, "name", "");
        region.offset_bytes = DictInt(r, "offset_bytes", 0);
        region.stride_bytes = DictInt(r, "stride_bytes", 0);
        region.unit_bytes = DictInt(r, "unit_bytes", 0);
        region.num_units = DictInt(r, "num_units", 0);
        region.units_per_stride = DictInt(r, "units_per_stride", 1);
        pool.regions.push_back(std::move(region));
      }
    }
    out.push_back(std::move(pool));
  }
  return out;
}

std::vector<reshard::ClientPoolSpans> SpansOf(nb::handle sequence) {
  std::vector<reshard::ClientPoolSpans> out;
  for (nb::handle item : sequence) {
    nb::dict d = nb::cast<nb::dict>(item);
    reshard::ClientPoolSpans entry;
    entry.tag = DictStr(d, "tag", "");
    for (nb::handle block : d["block_ids"]) {
      entry.block_ids.push_back(nb::cast<int64_t>(block));
    }
    entry.declared_bytes = DictInt(d, "declared_bytes", 0);
    entry.dst_space_version =
        static_cast<int32_t>(DictInt(d, "dst_space_version", 0));
    for (nb::handle span_item : d["spans"]) {
      // 8 fields (legacy) or 9 with the trailing dst_unit_ordinal (-1 =
      // every destination, >= 0 = one destination unit).
      nb::tuple t = nb::cast<nb::tuple>(span_item);
      if (t.size() != 8 && t.size() != 9) {
        throw std::runtime_error(
            "byte span tuple must have 8 fields (9 with dst_unit_ordinal)");
      }
      reshard::ClientByteSpan span;
      span.src_block_ordinal = nb::cast<int64_t>(t[0]);
      span.src_offset_bytes = nb::cast<int64_t>(t[1]);
      span.dst_block_index = nb::cast<int64_t>(t[2]);
      span.dst_offset_bytes = nb::cast<int64_t>(t[3]);
      span.size_bytes = nb::cast<int64_t>(t[4]);
      span.src_stride_bytes = nb::cast<int64_t>(t[5]);
      span.dst_stride_bytes = nb::cast<int64_t>(t[6]);
      span.count = nb::cast<int64_t>(t[7]);
      if (t.size() == 9) {
        span.dst_unit_ordinal = static_cast<int32_t>(nb::cast<int64_t>(t[8]));
      }
      entry.spans.push_back(span);
    }
    out.push_back(std::move(entry));
  }
  return out;
}

void ThrowIfError(const absl::Status& status) {
  if (!status.ok()) {
    throw std::runtime_error(std::string(status.message()));
  }
}

// start_transfer failure that left no receive on the destination. Python sees
// it as TransferReleasedError, a RuntimeError with the same text.
class TransferReleasedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct ClientHandle {
  std::unique_ptr<reshard::ReshardClient> client;
};

}  // namespace reshardpb2
}  // namespace kv_cache
}  // namespace tpu_raiden

using ::tpu_raiden::kv_cache::ToStdStringVector;

// Mooncake dlopen()s this extension to serve the handles that its
// mooncake_provider submodule exports, so the entry point is defined here, in
// the extension's own sources; marked weak so binaries statically linking both
// _tpu_raiden_jax and _tpu_raiden_torch merge the identical definitions
// cleanly. See tpu_sync/solutions/mooncake/mooncake_provider.h.
extern "C" __attribute__((weak)) int mc_tpu_buffer_provider_get(
    raiden::mooncake::ProviderTable* out) {
  return raiden::mooncake::GetProviderTable(out);
}

NB_MODULE(_tpu_raiden_torch, m) {
  // =========================================================================
  // 1. Bind RaidenFuture
  // =========================================================================
  nb::class_<tpu_raiden::RaidenFuture>(m, "RaidenFuture")
      .def("Await",
           [](tpu_raiden::RaidenFuture& self) {
             nb::gil_scoped_release release;
             absl::Status status = self.Await();
             if (!status.ok()) {
               throw std::runtime_error("Async copy failed: " +
                                        std::string(status.message()));
             }
           })
      .def("wait",
           [](tpu_raiden::RaidenFuture& self) {
             nb::gil_scoped_release release;
             absl::Status status = self.Await();
             if (!status.ok()) {
               throw std::runtime_error("Async copy failed: " +
                                        std::string(status.message()));
             }
           })
      .def("IsReady", &tpu_raiden::RaidenFuture::IsReady)
      .def("is_ready", &tpu_raiden::RaidenFuture::IsReady)
      // Non-blocking success check; valid once is_ready() is true. True if the
      // transfer is still pending or completed successfully, False if a ready
      // event carries an error. Lets pollers distinguish success from failure
      // without calling the blocking Await() (which can deadlock the live
      // model).
      .def("ok",
           [](tpu_raiden::RaidenFuture& self) { return self.PollError().ok(); })
      // Non-blocking error message ("" when ok); pair with ok() for logging.
      .def("error_message", [](tpu_raiden::RaidenFuture& self) {
        absl::Status status = self.PollError();
        return status.ok() ? std::string() : std::string(status.message());
      });

  nb::class_<tpu_raiden::kv_cache::backends::ParallelismConfig>(
      m, "ParallelismConfig")
      .def(nb::init<>())
      .def_rw("tp_rank",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::tp_rank)
      .def_rw("tp_size",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::tp_size)
      .def_rw("pcp_rank",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pcp_rank)
      .def_rw("pcp_size",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pcp_size)
      .def_rw("pp_rank",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pp_rank)
      .def_rw("pp_size",
              &tpu_raiden::kv_cache::backends::ParallelismConfig::pp_size);

  nb::class_<tpu_raiden::kv_cache::BackendConfig>(m, "BackendConfig")
      .def(nb::init<>())
      .def_rw("type", &tpu_raiden::kv_cache::BackendConfig::type)
      .def_rw(
          "dynamically_loaded_backend_path",
          &tpu_raiden::kv_cache::BackendConfig::dynamically_loaded_backend_path)
      .def_rw("parallelism", &tpu_raiden::kv_cache::BackendConfig::parallelism)
      .def("set_property", &tpu_raiden::kv_cache::BackendConfig::SetProperty)
      .def("get_property", &tpu_raiden::kv_cache::BackendConfig::GetProperty,
           nb::arg("key"), nb::arg("default_value") = "");

  // =========================================================================
  // 2. Bind KVCacheManager
  // =========================================================================
  // Where a transfer's blocks live on a manager: its device KV caches, or its
  // host pool. `notify_for_read(source=)` and `start_read(destination=)` take
  // it; the api/torch wrapper maps the "device" / "host" literals onto it.
  nb::enum_<tpu_raiden::BlockLocation>(m, "BlockLocation")
      .value("DEVICE", tpu_raiden::BlockLocation::kDevice)
      .value("HOST", tpu_raiden::BlockLocation::kHost);

  auto manager_cls = nb::class_<KVCacheManager>(m, "KVCacheManager");
  manager_cls
      .def(nb::new_(xla::ValueOrThrowWrapper(KVCacheManager::Create)),
           nb::arg("device_tensors"), nb::arg("local_port") = nb::none(),
           nb::arg("host_blocks_to_allocate") = nb::none(),
           nb::arg("unsafe_skip_buffer_lock") = false,
           nb::arg("parallelism") = 1, nb::arg("raiden_worker_port") = 0,
           nb::arg("raiden_controller_address") = nb::none(),
           nb::arg("worker_id") = nb::none(), nb::arg("node_id") = 0,
           nb::arg("enable_shm") = false, nb::arg("local_control_port") = -1)
      .def(nb::new_(xla::ValueOrThrowWrapper(KVCacheManager::CreateWithNodeId)),
           nb::arg("kv_caches"), nb::arg("node_id"),
           nb::arg("local_control_port"), nb::arg("max_blocks"),
           nb::arg("num_slots"), nb::arg("timeout_s") = 120.0,
           nb::arg("unsafe_skip_buffer_lock") = true,
           nb::arg("parallelism") = 4, nb::arg("listener_port") = nb::none(),
           nb::arg("raiden_worker_port") = 0,
           nb::arg("raiden_controller_address") = nb::none(),
           nb::arg("worker_id") = nb::none(), nb::arg("enable_shm") = false,
           nb::arg("num_staging_layers") = nb::none())
      .def("node_id", &KVCacheManager::node_id)
      .def("get_raiden_worker_port", &KVCacheManager::GetRaidenWorkerPort)
      .def(
          "register_active_plan",
          [](KVCacheManager& self, uint64_t uuid,
             const nb::bytes& request_bytes, bool is_sender) {
            tpu_sync::rpc::StartTransferRequest request;
            if (!request.ParseFromArray(request_bytes.c_str(),
                                        request_bytes.size())) {
              throw std::runtime_error(
                  "KVCacheManager register_active_plan failed: invalid "
                  "StartTransferRequest bytes");
            }
            absl::Status status =
                self.RegisterActivePlan(uuid, request, is_sender);
            if (!status.ok()) {
              throw std::runtime_error(
                  "KVCacheManager register_active_plan failed: " +
                  std::string(status.message()));
            }
          },
          nb::arg("uuid"), nb::arg("request_bytes"), nb::arg("is_sender"))
      .def(
          "unregister_active_plan",
          [](KVCacheManager& self, uint64_t uuid) {
            absl::Status status = self.UnregisterActivePlan(uuid);
            // A plan that already settled is gone; unregistering it again is
            // a no-op rather than an error.
            if (absl::IsNotFound(status)) return;
            if (!status.ok()) {
              throw std::runtime_error(
                  "KVCacheManager unregister_active_plan failed: " +
                  std::string(status.message()));
            }
          },
          nb::arg("uuid"))
      .def(
          "cancel",
          [](KVCacheManager& self, uint64_t uuid) {
            return self.CancelTransferAndCheckSettled(uuid);
          },
          nb::arg("uuid"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "plan_host_blocks",
          [](KVCacheManager& self, uint64_t uuid,
             const std::vector<int64_t>& block_ids) {
            auto blocks = self.PlanHostBlocks(uuid, block_ids);
            if (!blocks.ok()) {
              throw std::runtime_error(std::string(blocks.status().message()));
            }
            return *std::move(blocks);
          },
          nb::arg("uuid"), nb::arg("block_ids"))
      .def(
          "receiver_addrs",
          [](const KVCacheManager& self, uint64_t uuid) {
            tpu_sync::rpc::ReceiverAddrsProto addrs;
            std::vector<tpu_sync::rpc::PoolHostAddrsProto> layers =
                self.LayerHostAddrs(uuid);
            for (size_t l = 0; l < layers.size(); ++l) {
              (*addrs.mutable_pools())[l] = std::move(layers[l]);
            }
            std::string bytes = addrs.SerializeAsString();
            return nb::bytes(bytes.data(), bytes.size());
          },
          nb::arg("uuid"))
      .def(
          "push_registered_plan",
          [](KVCacheManager& self, uint64_t uuid, const std::string& peer,
             const std::vector<int>& src_block_ids,
             const std::vector<int>& dst_block_ids, int layer_idx,
             int parallelism, const std::string& peregrine_endpoint) {
            absl::Status status = self.PushRegisteredPlan(
                uuid,
                tpu_raiden::transport::PeerEndpoint(peer, peregrine_endpoint),
                src_block_ids, dst_block_ids, layer_idx, parallelism);
            if (!status.ok()) {
              throw std::runtime_error(
                  "KVCacheManager push_registered_plan failed: " +
                  std::string(status.message()));
            }
          },
          nb::arg("uuid"), nb::arg("peer"), nb::arg("src_block_ids"),
          nb::arg("dst_block_ids"), nb::arg("layer_idx") = -1,
          nb::arg("parallelism") = 1, nb::arg("peregrine_endpoint") = "",
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "read_block_bytes",
          [](KVCacheManager& self, size_t layer_idx, int block_id) {
            auto status_or = self.ReadBlockBytes(layer_idx, block_id);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  "KVCacheManager read_block_bytes failed: " +
                  std::string(status_or.status().message()));
            }
            const std::string& data = status_or.value();
            return nb::bytes(data.data(), data.size());
          },
          nb::arg("layer_idx"), nb::arg("block_id"))
      .def(
          "write_block_bytes",
          [](KVCacheManager& self, size_t layer_idx, int block_id,
             const nb::bytes& payload) {
            std::string payload_str(payload.c_str(), payload.size());
            absl::Status status =
                self.WriteBlockBytes(layer_idx, block_id, payload_str);
            if (!status.ok()) {
              throw std::runtime_error(
                  "KVCacheManager write_block_bytes failed: " +
                  std::string(status.message()));
            }
          },
          nb::arg("layer_idx"), nb::arg("block_id"), nb::arg("payload"))
      .def(
          "RegisterRecv",
          [](KVCacheManager& self, uint64_t uuid, const std::string& req_id,
             int expected_block_count) {
            absl::Status status =
                self.RegisterRecv(uuid, req_id, expected_block_count);
            if (!status.ok()) {
              throw std::runtime_error("KVCacheManager RegisterRecv failed: " +
                                       std::string(status.message()));
            }
          },
          nb::arg("uuid"), nb::arg("req_id"), nb::arg("expected_block_count"))
      .def(
          "H2d",
          [](KVCacheManager& self,
             const std::vector<int64_t>& src_offsets_major_dim,
             const std::vector<int64_t>& dst_offsets_major_dim,
             const std::vector<int64_t>& copy_sizes_major_dim) {
            auto status_or =
                self.H2d(src_offsets_major_dim, dst_offsets_major_dim,
                         copy_sizes_major_dim);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  "KVCacheManager H2d failed: " +
                  std::string(status_or.status().message()));
            }
            return tpu_raiden::RaidenFuture{std::move(status_or.value())};
          },
          nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
          nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
          nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "D2h",
          [](KVCacheManager& self,
             const std::vector<int64_t>& src_offsets_major_dim,
             const std::vector<int64_t>& dst_offsets_major_dim,
             const std::vector<int64_t>& copy_sizes_major_dim) {
            auto status_or =
                self.D2h(src_offsets_major_dim, dst_offsets_major_dim,
                         copy_sizes_major_dim);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  "KVCacheManager D2h failed: " +
                  std::string(status_or.status().message()));
            }
            return tpu_raiden::RaidenFuture{std::move(status_or.value())};
          },
          nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
          nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
          nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "map_shared_memory",
          [](KVCacheManager& self, uintptr_t mapped_address,
             size_t pool_size_bytes, std::optional<size_t> page_nbytes) {
            absl::Status status = self.MapSharedMemory(
                mapped_address, pool_size_bytes, page_nbytes);
            if (!status.ok()) {
              if (status.code() == absl::StatusCode::kInvalidArgument) {
                throw std::invalid_argument(
                    "KVCacheManager.map_shared_memory failed: " +
                    std::string(status.message()));
              }
              throw std::runtime_error(
                  "KVCacheManager.map_shared_memory failed: " +
                  std::string(status.message()));
            }
          },
          nb::arg("mapped_address"), nb::arg("pool_size_bytes"),
          nb::arg("page_nbytes") = nb::none(),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "unmap_shared_memory",
          [](KVCacheManager& self) {
            absl::Status status = self.UnmapSharedMemory();
            if (!status.ok()) {
              throw std::runtime_error(absl::StrCat(
                  "KVCacheManager.unmap_shared_memory failed: ",
                  status.message()));
            }
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("is_shared_memory_mapped",
                   &KVCacheManager::is_shared_memory_mapped)
      .def(
          "h2d",
          [](KVCacheManager& self, const std::vector<int64_t>& block_ids,
             const std::vector<at::Tensor>& object_tensors, int64_t rank_id) {
            auto result = self.H2d(block_ids, object_tensors, rank_id);
            if (!result.ok()) {
              const auto code = result.status().code();
              if (code == absl::StatusCode::kInvalidArgument) {
                throw std::invalid_argument(
                    "KVCacheManager.h2d failed: " +
                    std::string(result.status().message()));
              }
              if (code == absl::StatusCode::kOutOfRange) {
                throw std::out_of_range(
                    "KVCacheManager.h2d failed: " +
                    std::string(result.status().message()));
              }
              throw std::runtime_error(
                  "KVCacheManager.h2d failed: " +
                  std::string(result.status().message()));
            }
            return tpu_raiden::RaidenFuture{std::move(result.value())};
          },
          nb::arg("block_ids"), nb::arg("object_tensors"), nb::arg("rank_id"),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "d2h",
          [](KVCacheManager& self, const std::vector<int64_t>& block_ids,
             const std::vector<at::Tensor>& object_tensors, int64_t rank_id) {
            auto result = self.D2h(block_ids, object_tensors, rank_id);
            if (!result.ok()) {
              const auto code = result.status().code();
              if (code == absl::StatusCode::kInvalidArgument) {
                throw std::invalid_argument(
                    "KVCacheManager.d2h failed: " +
                    std::string(result.status().message()));
              }
              if (code == absl::StatusCode::kOutOfRange) {
                throw std::out_of_range(
                    "KVCacheManager.d2h failed: " +
                    std::string(result.status().message()));
              }
              throw std::runtime_error(
                  "KVCacheManager.d2h failed: " +
                  std::string(result.status().message()));
            }
            return tpu_raiden::RaidenFuture{std::move(result.value())};
          },
          nb::arg("block_ids"), nb::arg("object_tensors"), nb::arg("rank_id"),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "D2hAutoAllocate",
          [](KVCacheManager& self,
             const std::vector<int64_t>& src_offsets_major_dim,
             const std::vector<int64_t>& copy_sizes_major_dim) {
            auto status_or = self.D2hAutoAllocate(src_offsets_major_dim,
                                                  copy_sizes_major_dim);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  "KVCacheManager D2hAutoAllocate failed: " +
                  std::string(status_or.status().message()));
            }
            return std::make_pair(
                status_or.value().first,
                tpu_raiden::RaidenFuture{std::move(status_or.value().second)});
          },
          nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
          nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{})
      .def(
          "H2hWrite",
          [](KVCacheManager& self, std::string peer,
             const std::vector<int>& src_block_ids) {
            auto status_or = self.H2hWrite(std::move(peer), src_block_ids);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  "KVCacheManager H2hWrite failed: " +
                  std::string(status_or.status().message()));
            }
            return std::make_pair(
                status_or.value().first,
                tpu_raiden::RaidenFuture{std::move(status_or.value().second)});
          },
          nb::arg("peer"), nb::arg("src_block_ids"),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "H2hRead",
          [](KVCacheManager& self, std::string peer,
             const std::vector<int>& src_block_ids) {
            auto status_or = self.H2hRead(std::move(peer), src_block_ids);
            if (!status_or.ok()) {
              throw std::runtime_error(
                  "KVCacheManager H2hRead failed: " +
                  std::string(status_or.status().message()));
            }
            return std::make_pair(
                status_or.value().first,
                tpu_raiden::RaidenFuture{std::move(status_or.value().second)});
          },
          nb::arg("peer"), nb::arg("src_block_ids"),
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("local_port", &KVCacheManager::local_port)
      .def_prop_ro("num_layers", &KVCacheManager::num_layers)
      .def_prop_ro("num_shards", &KVCacheManager::num_shards)
      .def_prop_ro("slice_byte_size", &KVCacheManager::slice_byte_size)
      .def_prop_ro("num_block_arrays", &KVCacheManager::num_block_arrays)
      .def("block_bytes", &KVCacheManager::block_bytes,
           nb::arg("block_array_idx"))
      .def_prop_ro("local_control_port", &KVCacheManager::local_control_port)
      .def("get_local_endpoints",
           [](const KVCacheManager& self) {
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
      .def_prop_ro("listener_port", &KVCacheManager::listener_port)
      .def_prop_ro("is_listener_active", &KVCacheManager::is_listener_active)
      .def_prop_ro("transfer_address", &KVCacheManager::transfer_address)
      .def_prop_ro("peregrine_transfer_address",
                   &KVCacheManager::peregrine_transfer_address)
      .def_prop_ro("listener_address", &KVCacheManager::listener_address)

      .def("notify_for_read", &KVCacheManager::NotifyForRead, nb::arg("req_id"),
           nb::arg("uuid"), nb::arg("block_ids"),
           nb::arg("source") = tpu_raiden::BlockLocation::kDevice)
      .def("cancel_read", &KVCacheManager::CancelRead, nb::arg("uuid"))
      .def(
          "start_read",
          [](KVCacheManager& self, const std::string& req_id, uint64_t uuid,
             nb::object remote_endpoint,
             const std::vector<int64_t>& remote_block_ids,
             const std::vector<int64_t>& local_block_ids, int parallelism,
             std::optional<std::vector<int64_t>> local_host_block_ids,
             tpu_raiden::BlockLocation destination) {
            if (nb::isinstance<nb::str>(remote_endpoint)) {
              self.StartRead(req_id, uuid,
                             nb::cast<std::string>(remote_endpoint),
                             remote_block_ids, local_block_ids, parallelism,
                             local_host_block_ids, destination);
            } else if (nb::isinstance<nb::list>(remote_endpoint)) {
              std::vector<tpu_raiden::RaidenTransferEndpoint> descriptors;
              nb::list ep_list = nb::cast<nb::list>(remote_endpoint);
              for (size_t i = 0; i < ep_list.size(); ++i) {
                nb::dict d = nb::cast<nb::dict>(ep_list[i]);
                tpu_raiden::RaidenTransferEndpoint desc;
                desc.endpoint = nb::cast<std::string>(d["endpoint"]);
                desc.shards = nb::cast<std::vector<int64_t>>(d["shards"]);
                descriptors.push_back(std::move(desc));
              }
              self.StartRead(req_id, uuid, descriptors, remote_block_ids,
                             local_block_ids, parallelism, local_host_block_ids,
                             destination);
            } else {
              throw std::runtime_error(
                  "remote_endpoint must be str or list of dicts");
            }
          },
          nb::arg("req_id"), nb::arg("uuid"), nb::arg("remote_endpoint"),
          nb::arg("remote_block_ids"), nb::arg("local_block_ids"),
          nb::arg("parallelism") = 1,
          nb::arg("local_host_block_ids") = nb::none(),
          nb::arg("destination") = tpu_raiden::BlockLocation::kDevice)
      .def("complete_read",
           [](KVCacheManager& self) {
             auto completions = [&self] {
               nb::gil_scoped_release release;
               return self.CompleteReadWithDetails();
             }();
             // Error messages may contain raw bytes from a remote peer. Because
             // completion reports have already been drained, escape invalid
             // UTF-8 sequences rather than raising UnicodeDecodeError.
             auto to_py_str = [](const std::string& str) {
               return nb::steal<nb::str>(PyUnicode_DecodeUTF8(
                   str.data(), static_cast<Py_ssize_t>(str.size()),
                   "backslashreplace"));
             };
             // {req_id: {field: value}}, with unset fields omitted, so a new
             // TransferDetails field needs only one more line here.
             nb::dict details;
             for (const auto& [req_id, detail] : completions.details) {
               nb::dict fields;
               if (detail.completed_ns.has_value()) {
                 fields["completed_ns"] = *detail.completed_ns;
               }
               if (detail.elapsed_ns.has_value()) {
                 fields["elapsed_ns"] = *detail.elapsed_ns;
               }
               if (detail.peer.has_value()) {
                 fields["peer"] = to_py_str(*detail.peer);
               }
               if (detail.code.has_value()) {
                 fields["code"] = to_py_str(*detail.code);
               }
               if (detail.reason.has_value()) {
                 fields["reason"] = to_py_str(*detail.reason);
               }
               if (detail.phase.has_value()) {
                 fields["phase"] = to_py_str(*detail.phase);
               }
               details[nb::str(req_id.data(), req_id.size())] = fields;
             }
             return nb::make_tuple(completions.sent, completions.received,
                                   completions.failed, details);
           })
      .def(
          "register_kv_backends",
          [](KVCacheManager& self,
             const std::vector<tpu_raiden::kv_cache::BackendConfig>& configs) {
            self.RegisterKVBackends(configs);
          },
          nb::arg("configs"), "Registers optional backends on this worker.");
  tpu_raiden::torch_bindings::BindPoolApi<tpu_raiden::RaidenFuture>(
      manager_cls);
  manager_cls.attr("SUPPORTS_CANCEL") = true;
  m.attr("SUPPORTS_CANCEL") = true;

  // =========================================================================
  // 3. Bind WeightSynchronizer
  // =========================================================================
  nb::class_<WeightSynchronizer>(m, "WeightSynchronizer")
      .def(nb::new_(xla::ValueOrThrowWrapper(WeightSynchronizer::Create)),
           nb::arg("device_tensors"), nb::arg("local_port") = nb::none(),
           nb::arg("parallelism") = 1, nb::arg("listener_port") = nb::none(),
           nb::arg("bind_ip") = nb::none(),
           nb::arg("unsafe_skip_buffer_lock") = true,
           nb::arg("auto_h2d") = false,
           nb::arg("global_shard_indices") = nb::none())
      // Each element of `delta_layers` describes one delta-encoded weight
      // layer: (weight_layer_idx, patch_capacity, global_dimensions,
      // sender_shards_per_dimension, shard_starts, shard_sizes), the last two
      // with one entry per local shard.
      .def_static(
          "create_with_delta",
          [](const std::vector<std::vector<at::Tensor>>& device_tensors,
             const std::vector<std::tuple<
                 size_t, uint32_t, std::vector<int64_t>, std::vector<int64_t>,
                 std::vector<std::vector<int64_t>>,
                 std::vector<std::vector<int64_t>>>>& delta_layers,
             std::optional<int> local_port, int parallelism,
             std::optional<int> listener_port,
             std::optional<std::string> bind_ip, bool unsafe_skip_buffer_lock,
             bool auto_h2d,
             std::optional<std::vector<int64_t>> global_shard_indices) {
            tpu_raiden::weight_sync::DeltaSyncOptions delta;
            delta.layers.reserve(delta_layers.size());
            for (const auto& [weight_layer_idx, patch_capacity,
                              global_dimensions, sender_shards, shard_starts,
                              shard_sizes] : delta_layers) {
              if (shard_starts.size() != shard_sizes.size()) {
                throw std::invalid_argument(absl::StrCat(
                    "delta layer ", weight_layer_idx, ": shard_starts count (",
                    shard_starts.size(), ") != shard_sizes count (",
                    shard_sizes.size(), ")"));
              }
              tpu_raiden::weight_sync::DeltaLayerOptions layer;
              layer.weight_layer_idx = weight_layer_idx;
              layer.patch_capacity = patch_capacity;
              layer.global_dimensions = global_dimensions;
              layer.sender_shards_per_dimension = sender_shards;
              layer.shard_boxes.reserve(shard_starts.size());
              for (size_t i = 0; i < shard_starts.size(); ++i) {
                layer.shard_boxes.push_back(
                    {.start = shard_starts[i], .size = shard_sizes[i]});
              }
              delta.layers.push_back(std::move(layer));
            }
            return xla::ValueOrThrow(WeightSynchronizer::CreateWithDelta(
                device_tensors, delta, local_port, parallelism, listener_port,
                std::move(bind_ip), unsafe_skip_buffer_lock, auto_h2d,
                std::move(global_shard_indices)));
          },
          nb::arg("device_tensors"), nb::arg("delta_layers"),
          nb::arg("local_port") = nb::none(), nb::arg("parallelism") = 1,
          nb::arg("listener_port") = nb::none(),
          nb::arg("bind_ip") = nb::none(),
          nb::arg("unsafe_skip_buffer_lock") = true,
          nb::arg("auto_h2d") = false,
          nb::arg("global_shard_indices") = nb::none())
      // Returns (patch_layer_idx, weight_layer_idx, patch_capacity,
      // segment_words, segments_per_shard) per patch layer.
      .def("delta_patch_layers",
           [](const WeightSynchronizer& self) {
             std::vector<tpu_raiden::weight_sync::DeltaPatchLayerInfo> infos =
                 self.delta_patch_layers();
             std::vector<std::tuple<size_t, size_t, uint32_t, uint64_t,
                                    std::vector<size_t>>>
                 result;
             result.reserve(infos.size());
             for (const tpu_raiden::weight_sync::DeltaPatchLayerInfo& info :
                  infos) {
               result.emplace_back(info.patch_layer_idx, info.weight_layer_idx,
                                   info.patch_capacity, info.segment_words,
                                   info.segments_per_shard);
             }
             return result;
           })
      .def("staging_generation", &WeightSynchronizer::StagingGeneration,
           nb::arg("layer_idx"))
      .def("test_only_set_bandwidth_limit",
           &WeightSynchronizer::test_only_set_bandwidth_limit,
           nb::arg("test_only_simulated_egress_gbps") = 0.0,
           nb::arg("test_only_simulated_ingress_gbps") = 0.0)
      .def_static(
          "test_only_create_cpu_instance",
          [](size_t num_layers, size_t num_shards, size_t slice_byte_size,
             std::optional<int> local_port, int parallelism,
             std::optional<int> listener_port,
             std::optional<std::string> bind_ip, bool auto_h2d,
             std::optional<std::vector<int64_t>> global_shard_indices,
             double test_only_simulated_egress_gbps,
             double test_only_simulated_ingress_gbps) {
            return xla::ValueOrThrow(
                WeightSynchronizer::test_only_create_cpu_instance(
                    num_layers, num_shards, slice_byte_size, local_port,
                    parallelism, listener_port, bind_ip, auto_h2d,
                    global_shard_indices, test_only_simulated_egress_gbps,
                    test_only_simulated_ingress_gbps));
          },
          nb::arg("num_layers"), nb::arg("num_shards"),
          nb::arg("slice_byte_size"), nb::arg("local_port") = nb::none(),
          nb::arg("parallelism") = 1, nb::arg("listener_port") = nb::none(),
          nb::arg("bind_ip") = nb::none(), nb::arg("auto_h2d") = false,
          nb::arg("global_shard_indices") = nb::none(),
          nb::arg("test_only_simulated_egress_gbps") = 0.0,
          nb::arg("test_only_simulated_ingress_gbps") = 0.0)
      .def_static(
          "test_only_create_cpu_instance",
          [](size_t num_layers, size_t num_shards,
             std::vector<size_t> slice_byte_sizes,
             std::optional<int> local_port, int parallelism,
             std::optional<int> listener_port,
             std::optional<std::string> bind_ip, bool auto_h2d,
             std::optional<std::vector<int64_t>> global_shard_indices,
             double test_only_simulated_egress_gbps,
             double test_only_simulated_ingress_gbps) {
            return xla::ValueOrThrow(
                WeightSynchronizer::test_only_create_cpu_instance(
                    num_layers, num_shards, std::move(slice_byte_sizes),
                    local_port, parallelism, listener_port, bind_ip, auto_h2d,
                    global_shard_indices, test_only_simulated_egress_gbps,
                    test_only_simulated_ingress_gbps));
          },
          nb::arg("num_layers"), nb::arg("num_shards"),
          nb::arg("slice_byte_size"), nb::arg("local_port") = nb::none(),
          nb::arg("parallelism") = 1, nb::arg("listener_port") = nb::none(),
          nb::arg("bind_ip") = nb::none(), nb::arg("auto_h2d") = false,
          nb::arg("global_shard_indices") = nb::none(),
          nb::arg("test_only_simulated_egress_gbps") = 0.0,
          nb::arg("test_only_simulated_ingress_gbps") = 0.0)
      .def(
          "PushWeights",
          [](WeightSynchronizer& self, const std::vector<std::string>& peers) {
            absl::Status s = self.PushWeights(peers);
            if (!s.ok()) {
              throw std::runtime_error(
                  "WeightSynchronizer PushWeights failed: " +
                  std::string(s.message()));
            }
          },
          nb::arg("peers"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "bind_weights",
          [](WeightSynchronizer& self,
             const std::vector<std::vector<at::Tensor>>& device_tensors) {
            absl::Status s = self.BindWeights(device_tensors);
            if (!s.ok()) {
              throw std::runtime_error(
                  "WeightSynchronizer bind_weights failed: " +
                  std::string(s.message()));
            }
          },
          nb::arg("device_tensors"), nb::call_guard<nb::gil_scoped_release>())
      .def(
          "unbind_weights",
          [](WeightSynchronizer& self) { self.UnbindWeights(); },
          nb::call_guard<nb::gil_scoped_release>())

      .def(
          "D2h",
          [](WeightSynchronizer& self) {
            absl::StatusOr<raiden::PjRtCopyFuture> d2h_future = self.D2h();
            if (!d2h_future.ok()) {
              throw std::runtime_error(
                  "WeightSynchronizer D2H failed: " +
                  std::string(d2h_future.status().message()));
            }
            return tpu_raiden::RaidenFuture{*std::move(d2h_future)};
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "H2d",
          [](WeightSynchronizer& self, std::optional<uint64_t> uuid) {
            absl::StatusOr<raiden::PjRtCopyFuture> future =
                self.H2d(uuid.value_or(0));
            if (!future.ok()) {
              throw std::runtime_error(
                  absl::StrCat("WeightSynchronizer H2D failed: ",
                               future.status().message()));
            }
            absl::Status status = future->Await();
            if (!status.ok()) {
              throw std::runtime_error(absl::StrCat(
                  "WeightSynchronizer H2D copy failed: ", status.message()));
            }
          },
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("uuid") = nb::none())
      .def(
          "get_host_buffer",
          [](WeightSynchronizer& self, size_t layer_idx, size_t shard_idx)
              -> nb::ndarray<uint8_t, nb::pytorch, nb::c_contig> {
            xla::Future<absl::Span<uint8_t>> future =
                self.GetHostBufferWithLocalIndex(layer_idx, shard_idx);
            absl::Span<uint8_t> host_buffer;
            {
              nb::gil_scoped_release release;
              host_buffer = xla::ValueOrThrow(std::move(future).Await());
            }
            // The tensor aliases staging memory owned by `self`, its owner.
            // nanobind drops it under the GIL on whichever thread frees the
            // storage, and leaks it once the interpreter cannot be entered.
            size_t shape[1] = {host_buffer.size()};
            return nb::ndarray<uint8_t, nb::pytorch, nb::c_contig>(
                host_buffer.data(), 1, shape, nb::find(&self));
          },
          nb::arg("layer_idx") = 0, nb::arg("shard_idx") = 0)
      .def_prop_ro("local_port", &WeightSynchronizer::local_port)
      .def_prop_ro("listener_port", &WeightSynchronizer::listener_port)
      .def_prop_ro("is_listener_active",
                   &WeightSynchronizer::is_listener_active)
      .def("get_local_endpoints",
           [](const WeightSynchronizer& self) {
             auto eps = self.get_local_endpoints();
             nb::list py_eps;
             for (const auto& ep : eps) {
               nb::dict d;
               d["endpoint"] = ep.endpoint;
               d["shards"] = ep.shards;
               py_eps.append(d);
             }
             return py_eps;
           })
      .def_prop_ro("num_layers", &WeightSynchronizer::num_layers)
      .def_prop_ro("num_weight_layers", &WeightSynchronizer::num_weight_layers)
      .def_prop_ro("num_shards", &WeightSynchronizer::num_shards)
      .def_prop_ro("slice_byte_size", &WeightSynchronizer::slice_byte_size)
      .def("get_metrics", &WeightSynchronizer::GetMetrics)
      .def("reset_metrics", &WeightSynchronizer::ResetMetrics)
      .def(
          "set_skip_tiling",
          [](WeightSynchronizer& self, bool skip_all) {
            self.SetSkipTiling(skip_all);
          },
          nb::arg("skip_all"))
      .def(
          "set_skip_tiling",
          [](WeightSynchronizer& self, const std::vector<bool>& skip_tiling) {
            self.SetSkipTiling(skip_tiling);
          },
          nb::arg("skip_tiling"))
      .def(
          "wait_for_transfer_completion",
          [](WeightSynchronizer& self, std::optional<uint64_t> uuid) {
            absl::Status status =
                self.WaitForTransferCompletion(uuid.value_or(0));
            if (!status.ok()) {
              throw std::runtime_error("WaitForTransferCompletion failed: " +
                                       std::string(status.message()));
            }
          },
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("uuid") = nb::none());

  nb::class_<tpu_raiden::weight_sync::WeightSyncMetrics>(m, "WeightSyncMetrics")
      .def_ro("last_d2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_d2h_time_ms)
      .def_ro("last_h2d_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_time_ms)
      .def_ro("last_h2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2h_time_ms)
      .def_ro("last_staging_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_staging_time_ms)
      .def_ro("last_tiling_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_tiling_time_ms)
      .def_ro(
          "last_detiling_time_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::last_detiling_time_ms)
      .def_ro("last_total_push_resharded_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  last_total_push_resharded_time_ms)
      .def_ro("last_d2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_d2h_bytes)
      .def_ro("last_h2d_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_bytes)
      .def_ro("last_h2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2h_bytes)
      .def_ro("last_tiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_tiled_bytes)
      .def_ro("last_detiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_detiled_bytes)
      .def_ro("total_d2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_d2h_time_ms)
      .def_ro("total_h2d_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2d_time_ms)
      .def_ro("total_h2h_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2h_time_ms)
      .def_ro(
          "total_staging_time_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::total_staging_time_ms)
      .def_ro("total_tiling_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_tiling_time_ms)
      .def_ro(
          "total_detiling_time_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::total_detiling_time_ms)
      .def_ro("total_push_resharded_time_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  total_push_resharded_time_ms)
      .def_ro("total_d2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_d2h_bytes)
      .def_ro("total_h2d_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2d_bytes)
      .def_ro("total_h2h_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_h2h_bytes)
      .def_ro("total_tiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_tiled_bytes)
      .def_ro("total_detiled_bytes",
              &tpu_raiden::weight_sync::WeightSyncMetrics::total_detiled_bytes)
      .def_ro("d2h_call_count",
              &tpu_raiden::weight_sync::WeightSyncMetrics::d2h_call_count)
      .def_ro("push_resharded_call_count",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  push_resharded_call_count)
      .def_ro("last_delta_applied_elements",
              &tpu_raiden::weight_sync::WeightSyncMetrics::
                  last_delta_applied_elements)
      .def_ro(
          "last_delta_validate_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::last_delta_validate_ms)
      .def_ro("last_delta_apply_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_delta_apply_ms)
      .def_ro("last_delta_h2d_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_delta_h2d_ms)
      .def_ro(
          "last_h2h_recv_span_ms",
          &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2h_recv_span_ms)
      .def_ro("last_h2d_active_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_active_ms)
      .def_ro("last_h2d_span_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_span_ms)
      .def_ro("last_h2d_work_ms",
              &tpu_raiden::weight_sync::WeightSyncMetrics::last_h2d_work_ms);

  // =========================================================================
  // 4. Bind KVCacheStore
  // =========================================================================
  nb::class_<tpu_raiden::kv_cache::RaidenId>(m, "RaidenId")
      .def(nb::init<std::string, std::string, std::string, int>(),
           nb::arg("job_name") = "", nb::arg("job_replica_id") = "",
           nb::arg("data_name") = "", nb::arg("data_replica_idx") = 0)
      .def_rw("job_name", &tpu_raiden::kv_cache::RaidenId::job_name)
      .def_rw("job_replica_id", &tpu_raiden::kv_cache::RaidenId::job_replica_id)
      .def_rw("data_name", &tpu_raiden::kv_cache::RaidenId::data_name)
      .def_rw("data_replica_idx",
              &tpu_raiden::kv_cache::RaidenId::data_replica_idx)
      .def("empty", &tpu_raiden::kv_cache::RaidenId::empty)
      .def(nb::self == nb::self)
      .def(nb::self != nb::self)
      .def("__hash__",
           [](const tpu_raiden::kv_cache::RaidenId& id) {
             return tpu_raiden::RaidenIdHash()(id);
           })
      .def("__repr__",
           [](const tpu_raiden::kv_cache::RaidenId& id) {
             return absl::StrCat(
                 "RaidenId(job_name='", id.job_name, "', job_replica_id='",
                 id.job_replica_id, "', data_name='", id.data_name,
                 "', data_replica_idx=", id.data_replica_idx, ")");
           })
      .def("__str__", [](const tpu_raiden::kv_cache::RaidenId& id) {
        return absl::StrCat(
            "RaidenId(job_name='", id.job_name, "', job_replica_id='",
            id.job_replica_id, "', data_name='", id.data_name,
            "', data_replica_idx=", id.data_replica_idx, ")");
      });

  nb::enum_<tpu_raiden::kv_cache::BlockStatus>(m, "BlockStatus")
      .value("INIT", tpu_raiden::kv_cache::BlockStatus::INIT)
      .value("REMOTE", tpu_raiden::kv_cache::BlockStatus::REMOTE)
      .value("HBM", tpu_raiden::kv_cache::BlockStatus::HBM)
      .value("HOST", tpu_raiden::kv_cache::BlockStatus::HOST)
      .value("HOST_AND_HBM", tpu_raiden::kv_cache::BlockStatus::HOST_AND_HBM)
      .value("SHARED_STORAGE",
             tpu_raiden::kv_cache::BlockStatus::SHARED_STORAGE);

  nb::enum_<tpu_raiden::kv_cache::LookupMatchMode>(m, "LookupMatchMode")
      .value("PREFIX", tpu_raiden::kv_cache::LookupMatchMode::kPrefix)
      .value("SUBSET", tpu_raiden::kv_cache::LookupMatchMode::kSubset);

  nb::class_<tpu_raiden::kv_cache::RaidenBlockId>(m, "RaidenBlockId")
      .def(nb::init<tpu_raiden::kv_cache::RaidenId, int,
                    tpu_raiden::kv_cache::BlockStatus>(),
           nb::arg("raiden_id") = tpu_raiden::kv_cache::RaidenId(),
           nb::arg("host_block_id") = -1,
           nb::arg("status") = tpu_raiden::kv_cache::BlockStatus::INIT)
      .def(nb::init<tpu_raiden::kv_cache::RaidenId, int, int,
                    tpu_raiden::kv_cache::BlockStatus>(),
           nb::arg("raiden_id") = tpu_raiden::kv_cache::RaidenId(),
           nb::arg("host_block_id") = -1, nb::arg("device_block_id") = -1,
           nb::arg("status") = tpu_raiden::kv_cache::BlockStatus::INIT)
      .def_rw("raiden_id", &tpu_raiden::kv_cache::RaidenBlockId::raiden_id)
      .def_rw("host_block_id",
              &tpu_raiden::kv_cache::RaidenBlockId::host_block_id)
      .def_rw("device_block_id",
              &tpu_raiden::kv_cache::RaidenBlockId::device_block_id)
      .def_rw("status", &tpu_raiden::kv_cache::RaidenBlockId::status);

  nb::class_<tpu_raiden::kv_cache::KVCacheStoreWrapper>(m, "KVCacheStore")
      .def(nb::init<size_t, std::string, tpu_raiden::kv_cache::RaidenId, int,
                    int64_t, std::string, int, int, std::string,
                    std::vector<tpu_raiden::kv_cache::BackendConfig>>(),
           nb::arg("capacity"), nb::arg("global_registry_address") = "",
           nb::arg("raiden_id") = tpu_raiden::kv_cache::RaidenId(),
           // No defaults: every KVCacheStore has a controller and a
           // publishable address, so 0/"" are not
           // valid values a caller can fall into by omission.
           nb::arg("num_shards"), nb::arg("shard_size_bytes") = 0,
           nb::arg("store_server_ip"), nb::arg("raiden_controller_port") = 0,
           // When expected_worker_count > 0, constructor blocks until that
           // many workers have registered with the controller (times out and
           // throws after RAIDEN_EXPECTED_WORKERS_TIMEOUT_S, default 120s).
           nb::arg("expected_worker_count") = 0,
           // KV pool group this store's KVTransferSpec is published under
           // (see global_registry.proto); empty falls back to
           // raiden_id.job_name.
           nb::arg("kv_pool_group") = "",
           nb::arg("secondary_backend_configs") =
               std::vector<tpu_raiden::kv_cache::BackendConfig>{},
           // Release the GIL during construction so concurrent in-process
           // Python threads (e.g., worker registration threads) can run and
           // avoid deadlocking on the expected_worker_count barrier.
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro(
          "raiden_id",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
            return (*self).raiden_id();
          },
          "Returns the RaidenId associated with this store.")
      .def_prop_ro("raiden_controller_address",
                   [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
                     return self->raiden_controller_address();
                   })
      // 0 when this store does not host a reshard service (regular stores);
      // set on stores built via create_reshard_store.
      .def_prop_ro("reshard_service_port",
                   [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
                     return self->reshard_service()
                                ? self->reshard_service()->port()
                                : 0;
                   })
      // 0.0 when this store does not host a reshard service; otherwise the
      // registry TTL the reshard service was created with.
      .def_prop_ro(
          "request_registry_ttl_s",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
            return self->reshard_service()
                       ? self->reshard_service()->request_registry_ttl_s()
                       : 0.0;
          })
      .def_prop_ro("store_server_address",
                   [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
                     return self->store_server_address();
                   })
      .def(
          "lookup",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes, bool enable_global,
             bool pin_found, bool host_resident_only,
             tpu_raiden::kv_cache::LookupMatchMode mode) {
            auto hashes = ToStdStringVector(block_hashes);
            tpu_raiden::kv_cache::LookupOptions options;
            options.enable_global = enable_global;
            options.pin_found = pin_found;
            options.host_resident_only = host_resident_only;
            options.match_mode = mode;
            // Released around the C++ call ONLY. ToStdStringVector above and
            // nb::bytes below touch CPython refcounts, so they must run with
            // the GIL held.
            auto res = [&] {
              nb::gil_scoped_release release;
              return self->Lookup(hashes, options);
            }();
            if (!res.ok()) {
              throw std::runtime_error(absl::StrCat(
                  "KVCacheStore lookup failed: ", res.status().message()));
            }
            std::vector<
                std::pair<nb::bytes, tpu_raiden::kv_cache::RaidenBlockId>>
                py_res;
            py_res.reserve(res.value().size());
            for (const auto& pair : res.value()) {
              py_res.push_back(std::make_pair(
                  nb::bytes(pair.first.data(), pair.first.size()),
                  pair.second));
            }
            return py_res;
          },
          nb::arg("block_hashes"), nb::arg("enable_global") = false,
          nb::arg("pin_found") = true, nb::arg("host_resident_only") = false,
          nb::arg("mode") = tpu_raiden::kv_cache::LookupMatchMode::kPrefix,
          "Checks the LRU directory and secondary storage tiers for cached "
          "block hashes. In LookupMatchMode.PREFIX (default), returns matched "
          "replica pairs prior to the first miss. In LookupMatchMode.SUBSET, "
          "checks every hash independently across host RAM and storage tiers, "
          "skipping misses and returning all matches in input order (or "
          "snapshotting host RAM when block_hashes is empty); cannot be "
          "combined with enable_global=true. Pins every local hit unless "
          "pin_found is false. When host_resident_only is true, targets only "
          "local host DRAM (HOST / HOST_AND_HBM), skipping HBM-only entries "
          "and secondary storage tiers (cannot be combined with "
          "enable_global=true).")
      .def(
          "insert",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<tpu_raiden::kv_cache::RaidenBlockId>& slices,
             bool on_host) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            absl::Status status = self->Insert(hashes, slices, on_host);
            // A REMOTE slice is a caller bug, not a full cache: surface it as
            // ValueError instead of an indistinguishable False.
            if (absl::IsInvalidArgument(status)) {
              throw std::invalid_argument(std::string(status.message()));
            }
            return status.ok();
          },
          nb::arg("block_hashes"), nb::arg("slices"), nb::arg("on_host"))
      .def("capacity",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             return self->capacity();
           })
      .def(
          "release",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes) {
            auto hashes = ToStdStringVector(block_hashes);
            self->Release(hashes);
          },
          nb::arg("block_hashes"))
      .def(
          "evict",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes) -> size_t {
            auto hashes = ToStdStringVector(block_hashes);
            // Release the GIL before calling Evict: Evict acquires backend
            // locks and synchronously invokes the Python eviction callback,
            // which acquires the GIL.
            nb::gil_scoped_release release;
            return self->Evict(hashes);
          },
          nb::arg("block_hashes"))
      .def(
          "read_remote",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<tpu_raiden::kv_cache::RaidenBlockId>& slices,
             const std::vector<int32_t>& device_block_ids) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->ReadRemote(hashes, slices, device_block_ids).ok();
          },
          nb::arg("block_hashes"), nb::arg("slices"),
          nb::arg("device_block_ids"))
      .def("poll_remote_read_status",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             // Poll drains whatever futures completed and can make blocking
             // RPCs on the way -- every poll entry point drains every
             // operation kind, so even this read-status poll makes one
             // verdict call per outstanding remote save. Holding the GIL
             // across that stalls every Python thread,
             // not just this one.
             //
             // Released around the C++ call ONLY. The nb::bytes below are
             // Python objects, so building them and letting std::make_tuple
             // copy the vectors touches CPython refcounts, which must happen
             // with the GIL held. This is why nb::call_guard is wrong here:
             // it would span the whole lambda, including that.
             std::vector<std::string> done, failed, pending;
             {
               nb::gil_scoped_release release;
               std::tie(done, failed, pending) = self->PollRemoteReadStatus();
             }
             std::vector<nb::bytes> py_done, py_failed, py_pending;
             py_done.reserve(done.size());
             for (const auto& h : done) {
               py_done.push_back(nb::bytes(h.data(), h.size()));
             }
             py_failed.reserve(failed.size());
             for (const auto& h : failed) {
               py_failed.push_back(nb::bytes(h.data(), h.size()));
             }
             py_pending.reserve(pending.size());
             for (const auto& h : pending) {
               py_pending.push_back(nb::bytes(h.data(), h.size()));
             }
             return std::make_tuple(py_done, py_failed, py_pending);
           })
      .def(
          "save",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::optional<tpu_raiden::kv_cache::RaidenId>& dst_raiden_id)
              -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->Save(hashes, dst_raiden_id).ok();
          },
          nb::arg("block_hashes"), nb::arg("dst_raiden_id") = nb::none())
      .def(
          "load",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<int>& device_block_ids) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->Load(hashes, device_block_ids).ok();
          },
          nb::arg("block_hashes"), nb::arg("device_block_ids"))
      .def(
          "load",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             const std::vector<nb::bytes>& block_hashes,
             const std::vector<tpu_raiden::kv_cache::RaidenBlockId>& slices,
             const std::vector<int>& device_block_ids) -> bool {
            auto hashes = ToStdStringVector(block_hashes);
            return self->Load(hashes, slices, device_block_ids).ok();
          },
          nb::arg("block_hashes"), nb::arg("slices"),
          nb::arg("device_block_ids"))
      .def("poll_save_status",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             // Released around the C++ call ONLY. The subsequent nb::bytes
             // initialization happens with the GIL held (nb::call_guard
             // is wrong here since it would span the whole lambda).
             // See poll_remote_read_status for the detailed stall analysis.
             // Five vectors. `existing` and `unregistered` annotate REMOTE
             // save failures rather than being outcomes of their own, and are
             // empty for local saves. See KVCacheStore::PollSaveStatus.
             std::vector<std::string> done, failed, pending, existing,
                 unregistered;
             {
               nb::gil_scoped_release release;
               auto res = self->PollSaveStatus();
               done = std::move(res.done);
               failed = std::move(res.failed);
               pending = std::move(res.pending);
               existing = std::move(res.existing);
               unregistered = std::move(res.unregistered);
             }
             std::vector<nb::bytes> py_done, py_failed, py_pending, py_existing,
                 py_unregistered;
             py_done.reserve(done.size());
             for (const auto& h : done) {
               py_done.push_back(nb::bytes(h.data(), h.size()));
             }
             py_failed.reserve(failed.size());
             for (const auto& h : failed) {
               py_failed.push_back(nb::bytes(h.data(), h.size()));
             }
             py_pending.reserve(pending.size());
             for (const auto& h : pending) {
               py_pending.push_back(nb::bytes(h.data(), h.size()));
             }
             py_existing.reserve(existing.size());
             for (const auto& h : existing) {
               py_existing.push_back(nb::bytes(h.data(), h.size()));
             }
             py_unregistered.reserve(unregistered.size());
             for (const auto& h : unregistered) {
               py_unregistered.push_back(nb::bytes(h.data(), h.size()));
             }
             return std::make_tuple(py_done, py_failed, py_pending, py_existing,
                                    py_unregistered);
           })
      .def("poll_load_status",
           [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self) {
             // Released around the C++ call ONLY. The subsequent nb::bytes
             // initialization happens with the GIL held (nb::call_guard
             // is wrong here since it would span the whole lambda).
             // See poll_remote_read_status for the detailed stall analysis.
             std::vector<std::string> done, failed, pending;
             {
               nb::gil_scoped_release release;
               auto res = self->PollLoadStatus();
               done = std::move(res.done);
               failed = std::move(res.failed);
               pending = std::move(res.pending);
             }
             std::vector<nb::bytes> py_done, py_failed, py_pending;
             py_done.reserve(done.size());
             for (const auto& h : done) {
               py_done.push_back(nb::bytes(h.data(), h.size()));
             }
             py_failed.reserve(failed.size());
             for (const auto& h : failed) {
               py_failed.push_back(nb::bytes(h.data(), h.size()));
             }
             py_pending.reserve(pending.size());
             for (const auto& h : pending) {
               py_pending.push_back(nb::bytes(h.data(), h.size()));
             }
             return std::make_tuple(py_done, py_failed, py_pending);
           })
      .def(
          "set_eviction_callback",
          [](tpu_raiden::kv_cache::KVCacheStoreWrapper& self,
             nb::object py_cb) {
            if (py_cb.is_none()) {
              self->SetEvictionCallback(nullptr);
              return;
            }
            nb::callable cb_callable = nb::cast<nb::callable>(py_cb);
            // The callback outlives this call and is released by whichever
            // thread drops it last -- possibly the background eviction
            // thread, which holds no GIL. Own the handle through a deleter
            // that takes the GIL, so its refcount is only touched with the
            // GIL held; copying the shared_ptr itself is GIL-free.
            auto callable = std::shared_ptr<nb::callable>(
                new nb::callable(std::move(cb_callable)),
                [](nb::callable* held) {
                  nb::gil_scoped_acquire acquire;
                  delete held;
                });
            self->SetEvictionCallback(
                [callable = std::move(callable)](
                    absl::Span<const std::string> evicted) {
                  nb::gil_scoped_acquire acquire;
                  std::vector<nb::bytes> py_evicted;
                  py_evicted.reserve(evicted.size());
                  for (const auto& h : evicted) {
                    py_evicted.push_back(nb::bytes(h.data(), h.size()));
                  }
                  try {
                    (*callable)(py_evicted);
                  } catch (...) {
                    // Ignore Python exceptions to avoid terminating host
                    // process.
                  }
                });
          },
          nb::arg("callback").none());

  // Capability marker for connectors' version-skew probe: present and true
  // iff the KV cache store composes a per-worker KVTransferSpec when its
  // workers register different block arrays.
  m.attr("kv_cache_store_supports_per_worker_kv_transfer_spec") = true;

  nb::exception<::tpu_raiden::kv_cache::reshardpb2::TransferReleasedError>(
      m, "TransferReleasedError", PyExc_RuntimeError);

  // C++-owned reshard client. The facade-compatible surface is provided by
  // tpu_raiden/api/torch/reshard_client.py on top of this binding.
  nb::class_<::tpu_raiden::kv_cache::reshardpb2::ClientHandle>(m,
                                                               "ReshardClient")
      .def(
          "__init__",
          [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle* self,
             const std::string& address) {
            new (self)::tpu_raiden::kv_cache::reshardpb2::ClientHandle();
            self->client =
                std::make_unique<tpu_raiden::kv_cache::reshard::ReshardClient>(
                    address);
          },
          nb::arg("controller_address"))
      .def(
          "register_work_unit",
          [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
             const ::tpu_raiden::kv_cache::reshardpb2::UnitTuple& unit,
             const std::vector<std::string>& shards,
             const std::string& control_plane_rpc_address,
             const std::vector<int64_t>& mesh_shape,
             const std::vector<int32_t>& layout,
             const std::vector<int64_t>& global_shape, int32_t itemsize,
             bool has_pool_manifest, nb::object pool_manifest,
             std::optional<std::string> layout_fingerprint,
             std::optional<int64_t> page_tokens,
             std::optional<int32_t> transfer_parallelism,
             std::optional<int32_t> transfer_rank, bool has_variables,
             const std::vector<nb::bytes>& variables,
             const std::vector<std::string>& peregrine_endpoints) {
            tpu_raiden::kv_cache::reshard::RegisterWorkUnitArgs args;
            args.unit = ::tpu_raiden::kv_cache::reshardpb2::UnitOf(unit);
            args.shards = shards;
            args.peregrine_endpoints = peregrine_endpoints;
            args.control_plane_rpc_address = control_plane_rpc_address;
            args.mesh_shape = mesh_shape;
            args.layout = layout;
            args.global_shape = global_shape;
            args.itemsize = itemsize;
            args.has_pool_manifest = has_pool_manifest;
            if (has_pool_manifest) {
              args.pool_manifest =
                  ::tpu_raiden::kv_cache::reshardpb2::ManifestOf(pool_manifest);
            }
            args.layout_fingerprint = std::move(layout_fingerprint);
            args.page_tokens = page_tokens;
            args.transfer_parallelism = transfer_parallelism;
            args.transfer_rank = transfer_rank;
            args.has_variables = has_variables;
            for (const nb::bytes& payload : variables) {
              args.variables.emplace_back(payload.c_str(), payload.size());
            }
            nb::gil_scoped_release release;
            ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(
                self.client->RegisterWorkUnit(args));
          })
      .def("register_request_blocks",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::string& req_id, int64_t uuid,
              const ::tpu_raiden::kv_cache::reshardpb2::UnitTuple& unit,
              const std::vector<int64_t>& block_ids, nb::object pool_spans) {
             tpu_raiden::kv_cache::RaidenId unit_id =
                 ::tpu_raiden::kv_cache::reshardpb2::UnitOf(unit);
             std::vector<tpu_raiden::kv_cache::reshard::ClientPoolSpans> spans =
                 ::tpu_raiden::kv_cache::reshardpb2::SpansOf(pool_spans);
             nb::gil_scoped_release release;
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(
                 self.client->RegisterRequestBlocks(req_id, uuid, unit_id,
                                                    block_ids, spans));
           })
      .def("release_request_blocks",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::string& req_id, int64_t uuid) {
             nb::gil_scoped_release release;
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(
                 self.client->ReleaseRequestBlocks(req_id, uuid));
           })
      .def("complete_request_blocks",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::string& req_id, int64_t uuid,
              const ::tpu_raiden::kv_cache::reshardpb2::UnitTuple& unit) {
             tpu_raiden::kv_cache::RaidenId unit_id =
                 ::tpu_raiden::kv_cache::reshardpb2::UnitOf(unit);
             nb::gil_scoped_release release;
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(
                 self.client->CompleteRequestBlocks(req_id, uuid, unit_id));
           })
      .def("cancel_request_blocks_if_unclaimed",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::string& req_id, int64_t uuid) {
             nb::gil_scoped_release release;
             absl::StatusOr<bool> result =
                 self.client->CancelRequestBlocksIfUnclaimed(req_id, uuid);
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(result.status());
             return *result;
           })
      .def("get_request_block_status",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::vector<std::pair<std::string, int64_t>>& keys) {
             nb::gil_scoped_release release;
             absl::StatusOr<std::vector<int32_t>> result =
                 self.client->GetRequestBlockStatus(keys);
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(result.status());
             return *result;
           })
      .def("start_transfer",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::vector<::tpu_raiden::kv_cache::reshardpb2::UnitTuple>&
                  src_units,
              const std::vector<::tpu_raiden::kv_cache::reshardpb2::UnitTuple>&
                  dst_units,
              const std::string& req_id, bool use_block_chunks, bool is_sender,
              int64_t expected_block_count, int64_t uuid,
              const std::string& dst_controller_address,
              const std::string& src_controller_address, int32_t dst_mem_type,
              bool has_dst_device_block_ids,
              const std::vector<int64_t>& dst_device_block_ids,
              bool has_transfer_pool_tags,
              const std::vector<std::string>& transfer_pool_tags,
              const std::vector<int64_t>& dst_block_counts,
              const std::vector<int64_t>& dst_skip_bytes,
              const std::vector<int64_t>& dst_window_blocks) {
             tpu_raiden::kv_cache::reshard::StartTransferArgs args;
             for (const auto& unit : src_units) {
               args.src_units.push_back(
                   ::tpu_raiden::kv_cache::reshardpb2::UnitOf(unit));
             }
             for (const auto& unit : dst_units) {
               args.dst_units.push_back(
                   ::tpu_raiden::kv_cache::reshardpb2::UnitOf(unit));
             }
             args.req_id = req_id;
             args.use_block_chunks = use_block_chunks;
             args.is_sender = is_sender;
             args.expected_block_count = expected_block_count;
             args.uuid = uuid;
             args.dst_controller_address = dst_controller_address;
             args.src_controller_address = src_controller_address;
             args.dst_mem_type = dst_mem_type;
             args.has_dst_device_block_ids = has_dst_device_block_ids;
             args.dst_device_block_ids = dst_device_block_ids;
             args.has_transfer_pool_tags = has_transfer_pool_tags;
             args.transfer_pool_tags = transfer_pool_tags;
             args.dst_block_counts = dst_block_counts;
             args.dst_skip_bytes = dst_skip_bytes;
             args.dst_window_blocks = dst_window_blocks;
             nb::gil_scoped_release release;
             absl::StatusOr<bool> result = self.client->StartTransfer(args);
             if (tpu_raiden::kv_cache::reshard::IsTransferReleased(
                     result.status())) {
               throw ::tpu_raiden::kv_cache::reshardpb2::TransferReleasedError(
                   std::string(result.status().message()));
             }
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(result.status());
             return *result;
           })
      .def("get_transfer_status",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self,
              const std::string& req_id, int64_t uuid) {
             nb::gil_scoped_release release;
             absl::StatusOr<int32_t> result =
                 self.client->GetTransferStatus(req_id, uuid);
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(result.status());
             return *result;
           })
      .def("get_metadata",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self) {
             std::vector<std::string> serialized;
             {
               nb::gil_scoped_release release;
               absl::StatusOr<std::vector<std::string>> result =
                   self.client->GetMetadata();
               ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(
                   result.status());
               serialized = *std::move(result);
             }
             nb::list out;
             for (const std::string& payload : serialized) {
               out.append(nb::bytes(payload.data(), payload.size()));
             }
             return out;
           })
      .def("shutdown",
           [](::tpu_raiden::kv_cache::reshardpb2::ClientHandle& self) {
             nb::gil_scoped_release release;
             absl::StatusOr<bool> result = self.client->Shutdown();
             ::tpu_raiden::kv_cache::reshardpb2::ThrowIfError(result.status());
             return *result;
           });
  // Capability marker for the vLLM connector's version-skew probe: present
  // and true iff start_transfer accepts the dst_skip_bytes clip.
  m.attr("reshard_client_supports_dst_skip_bytes") = true;
  // Present and true iff start_transfer accepts the per-tag
  // dst_window_blocks bounded-staging window (chained sub-transfers).
  m.attr("reshard_client_supports_dst_window_blocks") = true;
  // Present and true iff get_request_block_status (the read-only registry
  // lifecycle probe) is bound.
  m.attr("reshard_client_supports_request_block_status") = true;

  // NOTE: KVCacheStoreWrapper is already bound above as "KVCacheStore";
  // nanobind keys class bindings by C++ type, so a second nb::class_ for the
  // same type is silently skipped ("type already registered") and the module
  // would end up without a ReshardStore attribute. Expose the reshard-store
  // factory as a free function returning the existing binding instead; the
  // Python ReshardStore facade wraps it.
  m.def(
      "create_reshard_store",
      [](tpu_raiden::kv_cache::RaidenId raiden_id, std::string store_server_ip,
         int raiden_controller_port, int reshard_service_port,
         double request_registry_ttl_s) {
        auto store = tpu_raiden::kv_cache::KVCacheStore::CreateReshardStore(
            std::move(raiden_id), store_server_ip, raiden_controller_port,
            reshard_service_port, request_registry_ttl_s);
        if (!store.ok()) {
          throw std::runtime_error(
              absl::StrCat("ReshardStore initialization failed: ",
                           store.status().message()));
        }
        return tpu_raiden::kv_cache::KVCacheStoreWrapper(std::move(*store));
      },
      nb::arg("raiden_id"), nb::arg("store_server_ip"),
      nb::arg("raiden_controller_port") = 0,
      nb::arg("reshard_service_port") = 0,
      nb::arg("request_registry_ttl_s") = 600.0,
      nb::call_guard<nb::gil_scoped_release>());
  // Capability marker for the library version supporting
  // request_registry_ttl_s.
  m.attr("reshard_store_supports_request_registry_ttl") = true;

  tpu_raiden::telemetry::BindTelemetryApi(m);

  // Raw device<->host DMA transfers over torch tensors, mirroring the JAX
  // _raw_transfer module. Mounted as a submodule so the wheel ships a single
  // ABI-dispatched extension instead of a second torch-linked .so.
  nb::module_ raw_transfer = m.def_submodule(
      "raw_transfer", "Raw device<->host DMA transfers for torch tensors.");
  ::raiden::BindTorchRawTransfer(raw_transfer);

  // Mounted inside this extension so it shares the hooks' FaultInjector.
  nb::module_ fault_injection = m.def_submodule(
      "fault_injection", "Fault and latency injection control for raiden.");
  tpu_raiden::BindFaultInjection(fault_injection);

  // TPU buffer provider for Mooncake TENT. Mounted here, like raw_transfer, so
  // the wheel needs no second torch-linked .so.
  nb::module_ mooncake_provider = m.def_submodule(
      "mooncake_provider", "TPU buffer provider for Mooncake TENT.");
  ::raiden::mooncake::BindMooncakeProvider(mooncake_provider);
}

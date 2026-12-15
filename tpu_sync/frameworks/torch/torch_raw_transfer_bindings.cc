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

#include "tpu_sync/frameworks/torch/torch_raw_transfer_bindings.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/vector.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "tpu_sync/core/raw_dma_pacer.h"
#include "tpu_sync/frameworks/torch/torch_nanobind_utils.h"
#include "tpu_sync/frameworks/torch/torch_raw_transfer.h"

namespace nb = nanobind;

namespace raiden {
namespace {

using TensorList = std::vector<at::Tensor>;

void AwaitAll(nb::object futures) {
  if (nb::isinstance<PjRtCopyFuture>(futures)) {
    PjRtCopyFuture& future = nb::cast<PjRtCopyFuture&>(futures);
    nb::gil_scoped_release release;
    absl::Status status = future.Await();
    if (!status.ok()) {
      throw std::runtime_error(std::string("Async copy failed: ") +
                               std::string(status.message()));
    }
    return;
  }
  for (nb::handle item : futures) {
    PjRtCopyFuture& future = nb::cast<PjRtCopyFuture&>(item);
    nb::gil_scoped_release release;
    absl::Status status = future.Await();
    if (!status.ok()) {
      throw std::runtime_error(std::string("Async copy failed: ") +
                               std::string(status.message()));
    }
  }
}

bool IsReady(nb::object futures) {
  if (nb::isinstance<PjRtCopyFuture>(futures)) {
    return nb::cast<PjRtCopyFuture&>(futures).IsReady();
  }
  for (nb::handle item : futures) {
    if (!nb::cast<PjRtCopyFuture&>(item).IsReady()) {
      return false;
    }
  }
  return true;
}

// Returns the process-wide raw DMA pacer; throws std::runtime_error (Python
// RuntimeError) if its environment configuration is invalid.
RawDmaPacer& GlobalRawDmaPacer() {
  absl::StatusOr<RawDmaPacer*> pacer = RawDmaPacer::Global();
  if (!pacer.ok()) {
    throw std::runtime_error(
        std::string("Invalid raw DMA pacing configuration: ") +
        std::string(pacer.status().message()));
  }
  return **pacer;
}

}  // namespace

void BindTorchRawTransfer(nb::module_& m) {
  nb::class_<RawHostBuffer>(m, "RawHostBuffer")
      .def(nb::init<int64_t>(), nb::arg("size_bytes"))
      .def_prop_ro("size_bytes", &RawHostBuffer::SizeBytes)
      .def_prop_ro("data_ptr", &RawHostBuffer::DataPtr)
      .def_prop_ro("is_pjrt_backed", &RawHostBuffer::IsPjRtBacked);

  nb::class_<PinnedHostView>(m, "PinnedHostView")
      .def(nb::init<const at::Tensor&>(), nb::arg("tpu_tensor"),
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("data_ptr", &PinnedHostView::DataPtr)
      .def_prop_ro("size_bytes", &PinnedHostView::SizeBytes)
      .def_prop_ro("layout", &PinnedHostView::Layout)
      .def_prop_ro("minor_to_major", &PinnedHostView::MinorToMajor)
      .def_prop_ro("tiles", &PinnedHostView::Tiles)
      .def_prop_ro("is_closed", &PinnedHostView::IsClosed)
      .def("close", &PinnedHostView::Close)
      .def(
          "__enter__",
          [](PinnedHostView& self) -> PinnedHostView& { return self; },
          nb::rv_policy::reference)
      .def(
          "__exit__",
          [](PinnedHostView& self, nb::object, nb::object, nb::object) {
            self.Close();
          },
          nb::arg("exc_type").none(), nb::arg("exc_val").none(),
          nb::arg("exc_tb").none());

  auto future_cls =
      nb::class_<PjRtCopyFuture>(m, "PjRtCopyFuture")
          .def("Await",
               [](PjRtCopyFuture& future) {
                 nb::gil_scoped_release release;
                 absl::Status status = future.Await();
                 if (!status.ok()) {
                   throw std::runtime_error(std::string("Async copy failed: ") +
                                            std::string(status.message()));
                 }
               })
          .def("wait",
               [](PjRtCopyFuture& future) {
                 nb::gil_scoped_release release;
                 absl::Status status = future.Await();
                 if (!status.ok()) {
                   throw std::runtime_error(std::string("Async copy failed: ") +
                                            std::string(status.message()));
                 }
               })
          .def("IsReady", &PjRtCopyFuture::IsReady)
          .def("is_ready", &PjRtCopyFuture::IsReady);
  m.attr("PjRtCopyFuture") = future_cls;

  nb::class_<PreparedTorchRawTransfer>(m, "PreparedTorchRawTransfer")
      .def(nb::new_([](const at::Tensor& tpu_tensor,
                       std::shared_ptr<RawHostBuffer> host_buffer,
                       bool unsafe_skip_buffer_lock) {
             return std::make_shared<PreparedTorchRawTransfer>(
                 tpu_tensor, host_buffer, unsafe_skip_buffer_lock);
           }),
           nb::arg("tpu_tensor"), nb::arg("host_buffer"),
           nb::arg("unsafe_skip_buffer_lock") = true)
      .def_prop_ro("physical_size_bytes",
                   &PreparedTorchRawTransfer::PhysicalSizeBytes)
      .def_prop_ro("host_buffer", &PreparedTorchRawTransfer::HostBuffer)
      .def("d2h_async", &PreparedTorchRawTransfer::D2HAsync,
           nb::call_guard<nb::gil_scoped_release>())
      .def("h2d_async", &PreparedTorchRawTransfer::H2DAsync,
           nb::call_guard<nb::gil_scoped_release>())
      .def("d2h", &PreparedTorchRawTransfer::D2H,
           nb::call_guard<nb::gil_scoped_release>())
      .def("h2d", &PreparedTorchRawTransfer::H2D,
           nb::call_guard<nb::gil_scoped_release>());

  m.def("await_all", &AwaitAll, nb::arg("futures"));
  m.def("is_ready", &IsReady, nb::arg("futures"));

  // Raw DMA pacing (see tpu_sync/core/raw_dma_pacer.h).
  m.def(
      "set_dma_pacing",
      [](int64_t max_inflight_bytes, int64_t chunk_bytes) {
        GlobalRawDmaPacer().SetOptions(
            RawDmaPacerOptions{max_inflight_bytes, chunk_bytes});
      },
      nb::arg("max_inflight_bytes"), nb::arg("chunk_bytes"));
  m.def("get_dma_pacing", []() {
    RawDmaPacer& pacer = GlobalRawDmaPacer();
    const RawDmaPacerOptions options = pacer.options();
    const RawDmaPacerStats stats = pacer.stats();
    nb::dict out;
    out["max_inflight_bytes"] = options.max_inflight_bytes;
    out["chunk_bytes"] = options.chunk_bytes;
    out["inflight_bytes"] = stats.inflight_bytes;
    out["peak_inflight_bytes"] = stats.peak_inflight_bytes;
    out["pending_pieces"] = stats.pending_pieces;
    out["issued_pieces"] = stats.issued_pieces;
    return out;
  });
  m.def("reset_dma_pacing_peak", []() { GlobalRawDmaPacer().ResetPeak(); });

  m.def("major_slice_bytes", &MajorSliceBytes, nb::arg("tpu_tensor"),
        nb::arg("unsafe_skip_buffer_lock") = false,
        nb::call_guard<nb::gil_scoped_release>());
  m.def("transfer_d2h_async", &TransferD2HAsync, nb::arg("src_arr"),
        nb::arg("dst_arr"), nb::kw_only(),
        nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
        nb::arg("unsafe_skip_buffer_lock") = false,
        nb::call_guard<nb::gil_scoped_release>());
  m.def("transfer_h2d_async", &TransferH2DAsync, nb::arg("src_arr"),
        nb::arg("dst_arr"), nb::kw_only(),
        nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
        nb::arg("unsafe_skip_buffer_lock") = false,
        nb::call_guard<nb::gil_scoped_release>());
  m.def(
      "transfer_d2h",
      [](const at::Tensor& src_arr, const at::Tensor& dst_arr,
         const std::vector<int64_t>& src_offsets_major_dim,
         const std::vector<int64_t>& dst_offsets_major_dim,
         const std::vector<int64_t>& copy_sizes_major_dim,
         bool unsafe_skip_buffer_lock) {
        auto future = TransferD2HAsync(src_arr, dst_arr, src_offsets_major_dim,
                                       dst_offsets_major_dim,
                                       copy_sizes_major_dim,
                                       unsafe_skip_buffer_lock);
        absl::Status status = future.Await();
        if (!status.ok()) {
          throw std::runtime_error(std::string("Async copy failed: ") +
                                   std::string(status.message()));
        }
      },
      nb::arg("src_arr"), nb::arg("dst_arr"), nb::kw_only(),
      nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
      nb::arg("unsafe_skip_buffer_lock") = false,
      nb::call_guard<nb::gil_scoped_release>());
  m.def(
      "transfer_h2d",
      [](const at::Tensor& src_arr, const at::Tensor& dst_arr,
         const std::vector<int64_t>& src_offsets_major_dim,
         const std::vector<int64_t>& dst_offsets_major_dim,
         const std::vector<int64_t>& copy_sizes_major_dim,
         bool unsafe_skip_buffer_lock) {
        auto future = TransferH2DAsync(src_arr, dst_arr, src_offsets_major_dim,
                                       dst_offsets_major_dim,
                                       copy_sizes_major_dim,
                                       unsafe_skip_buffer_lock);
        absl::Status status = future.Await();
        if (!status.ok()) {
          throw std::runtime_error(std::string("Async copy failed: ") +
                                   std::string(status.message()));
        }
      },
      nb::arg("src_arr"), nb::arg("dst_arr"), nb::kw_only(),
      nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
      nb::arg("unsafe_skip_buffer_lock") = false,
      nb::call_guard<nb::gil_scoped_release>());

  m.def("transfer_d2h_batch_async", &TransferD2HBatchAsync, nb::arg("src_arrs"),
        nb::arg("dst_arrs"), nb::kw_only(),
        nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
        nb::arg("unsafe_skip_buffer_lock") = false,
        nb::call_guard<nb::gil_scoped_release>());
  m.def("transfer_h2d_batch_async", &TransferH2DBatchAsync, nb::arg("src_arrs"),
        nb::arg("dst_arrs"), nb::kw_only(),
        nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
        nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
        nb::arg("unsafe_skip_buffer_lock") = false,
        nb::call_guard<nb::gil_scoped_release>());
  m.def(
      "transfer_d2h_batch",
      [](const TensorList& src_arrs, const TensorList& dst_arrs,
         const std::vector<int64_t>& src_offsets_major_dim,
         const std::vector<int64_t>& dst_offsets_major_dim,
         const std::vector<int64_t>& copy_sizes_major_dim,
         bool unsafe_skip_buffer_lock) {
        auto future = TransferD2HBatchAsync(
            src_arrs, dst_arrs, src_offsets_major_dim, dst_offsets_major_dim,
            copy_sizes_major_dim, unsafe_skip_buffer_lock);
        absl::Status status = future.Await();
        if (!status.ok()) {
          throw std::runtime_error(std::string("Async copy failed: ") +
                                   std::string(status.message()));
        }
      },
      nb::arg("src_arrs"), nb::arg("dst_arrs"), nb::kw_only(),
      nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
      nb::arg("unsafe_skip_buffer_lock") = false,
      nb::call_guard<nb::gil_scoped_release>());
  m.def(
      "transfer_h2d_batch",
      [](const TensorList& src_arrs, const TensorList& dst_arrs,
         const std::vector<int64_t>& src_offsets_major_dim,
         const std::vector<int64_t>& dst_offsets_major_dim,
         const std::vector<int64_t>& copy_sizes_major_dim,
         bool unsafe_skip_buffer_lock) {
        auto future = TransferH2DBatchAsync(
            src_arrs, dst_arrs, src_offsets_major_dim, dst_offsets_major_dim,
            copy_sizes_major_dim, unsafe_skip_buffer_lock);
        absl::Status status = future.Await();
        if (!status.ok()) {
          throw std::runtime_error(std::string("Async copy failed: ") +
                                   std::string(status.message()));
        }
      },
      nb::arg("src_arrs"), nb::arg("dst_arrs"), nb::kw_only(),
      nb::arg("src_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("dst_offsets_major_dim") = std::vector<int64_t>{},
      nb::arg("copy_sizes_major_dim") = std::vector<int64_t>{},
      nb::arg("unsafe_skip_buffer_lock") = false,
      nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace raiden

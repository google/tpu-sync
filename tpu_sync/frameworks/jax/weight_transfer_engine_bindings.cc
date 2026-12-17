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

#include "tpu_sync/frameworks/jax/weight_transfer_engine_bindings.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>  // IWYU pragma: keep
#include <nanobind/stl/pair.h>  // IWYU pragma: keep
#include <nanobind/stl/string.h>  // IWYU pragma: keep
#include <nanobind/stl/unique_ptr.h>  // IWYU pragma: keep
#include <nanobind/stl/vector.h>  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/weight_sync/host_staging_store.h"
#include "tpu_sync/weight_sync/weight_transfer_engine.h"

namespace nb = ::nanobind;

namespace tpu_raiden::jax {
namespace {

using ::tpu_raiden::weight_sync::HostStagingStore;
using ::tpu_raiden::weight_sync::WeightTransferEngine;

void ThrowIfError(const absl::Status& status) {
  if (!status.ok()) {
    throw std::runtime_error(status.ToString());
  }
}

template <typename T>
T ValueOrThrow(absl::StatusOr<T> result) {
  ThrowIfError(result.status());
  return *std::move(result);
}

absl::StatusOr<WeightTransferEngine::Options> BuildEngineOptions(
    int data_port, int control_port,
    const std::optional<std::string>& control_backend,
    std::string transfer_plan_holder) {
  WeightTransferEngine::Options options;
  options.data_port = data_port;
  options.control_port = control_port;
  options.transfer_plan_holder = std::move(transfer_plan_holder);
  if (control_backend.has_value()) {
    std::optional<ControlPipeBackendType> backend =
        ParseControlPipeBackendType(*control_backend);
    if (!backend.has_value() || *backend != ControlPipeBackendType::kGrpc) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported control_backend '", *control_backend,
                       "'; only 'grpc' is supported"));
    }
    ControlPipeConfig pipe_config;
    pipe_config.backend_type = *backend;
    pipe_config.allow_legacy_framing = false;
    options.control_pipe_config = std::move(pipe_config);
  }
  return options;
}

}  // namespace

void BindWeightTransferEngine(nb::module_& m) {
  nb::class_<WeightTransferEngine>(m, "WeightTransferEngine")
      .def(nb::new_([](const std::vector<size_t>& buffer_shard_byte_sizes,
                       size_t num_shards, int data_port, int control_port,
                       std::optional<std::string> control_backend,
                       std::string transfer_plan_holder) {
             WeightTransferEngine::Options options = ValueOrThrow(
                 BuildEngineOptions(data_port, control_port, control_backend,
                                    std::move(transfer_plan_holder)));
             nb::gil_scoped_release release;
             std::shared_ptr<HostStagingStore> host_staging =
                 ValueOrThrow(HostStagingStore::CreateAllocated(
                     buffer_shard_byte_sizes, num_shards));
             return ValueOrThrow(WeightTransferEngine::Create(
                 std::move(host_staging), std::move(options)));
           }),
           nb::arg("buffer_shard_byte_sizes"), nb::arg("num_shards"),
           nb::arg("data_port") = 0, nb::arg("control_port") = 0,
           nb::arg("control_backend") = nb::none(),
           nb::arg("transfer_plan_holder") = "")
      .def(
          "start",
          [](WeightTransferEngine& self) -> std::pair<int, int> {
            WeightTransferEngine::BoundPorts ports = ValueOrThrow(self.Start());
            return {ports.data_port, ports.control_port};
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def("shutdown", &WeightTransferEngine::Shutdown,
           nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace tpu_raiden::jax

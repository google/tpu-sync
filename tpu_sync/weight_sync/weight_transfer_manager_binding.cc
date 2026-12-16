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

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>  // IWYU pragma: keep
#include <nanobind/stl/string.h>  // IWYU pragma: keep
#include <nanobind/stl/unique_ptr.h>  // IWYU pragma: keep
#include <nanobind/stl/vector.h>  // IWYU pragma: keep
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/transfer_plan_cache.h"
#include "tpu_sync/weight_sync/weight_transfer_manager.h"
#include "tpu_sync/weight_sync/weight_transfer_spec.h"

namespace nb = ::nanobind;

namespace tpu_raiden::weight_sync {
namespace {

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

absl::StatusOr<absl::Duration> ParseTimeout(double timeout_s) {
  if (!std::isfinite(timeout_s) || timeout_s < 0.0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "timeout_s must be finite and non-negative, got ", timeout_s));
  }
  if (timeout_s == 0.0) {
    return absl::ZeroDuration();
  }
  return absl::Seconds(timeout_s);
}

absl::StatusOr<WeightTransferManager::Options> BuildOptions(
    int control_port, const std::optional<std::string>& control_backend) {
  WeightTransferManager::Options options;
  options.control_port = control_port;
  if (control_backend.has_value()) {
    std::optional<ControlPipeBackendType> backend =
        ParseControlPipeBackendType(*control_backend);
    if (!backend.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unknown control_backend '", *control_backend,
                       "'; expected one of 'grpc', 'tcp', or 'zmq'"));
    }
    ControlPipeConfig pipe_config;
    pipe_config.backend_type = *backend;
    pipe_config.allow_legacy_framing = false;
    options.control_pipe_config = std::move(pipe_config);
  }
  return options;
}

absl::StatusOr<std::shared_ptr<const CompiledTransferPlan>>
ParseCompiledTransferPlan(absl::string_view serialized_plan) {
  ::tpu_sync::proto::FetchTransferPlanResponse proto;
  if (!proto.ParseFromString(serialized_plan)) {
    return absl::InvalidArgumentError(
        "Failed to parse serialized FetchTransferPlanResponse bytes");
  }
  auto plan = std::make_shared<CompiledTransferPlan>();
  plan->plan_id = proto.plan_id();
  plan->bundle_specs.reserve(proto.bundle_specs_size());
  for (::tpu_sync::proto::WeightTransferSpecProto& spec_proto :
       *proto.mutable_bundle_specs()) {
    plan->bundle_specs.push_back(WeightTransferSpec{
        .bundle_id = spec_proto.bundle_id(),
        .request = std::move(*spec_proto.mutable_request()),
    });
  }
  return plan;
}

}  // namespace

NB_MODULE(_weight_transfer_manager, m) {
  nb::set_leak_warnings(false);

  nb::class_<WeightTransferManager>(m, "WeightTransferManager")
      .def(nb::new_([](int control_port,
                       std::optional<std::string> control_backend) {
             WeightTransferManager::Options options =
                 ValueOrThrow(BuildOptions(control_port, control_backend));
             nb::gil_scoped_release release;
             return ValueOrThrow(
                 WeightTransferManager::Create(std::move(options)));
           }),
           nb::arg("control_port") = 0, nb::arg("control_backend") = nb::none())
      .def(
          "start",
          [](WeightTransferManager& self) {
            return ValueOrThrow(self.Start());
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def("shutdown", &WeightTransferManager::Shutdown,
           nb::call_guard<nb::gil_scoped_release>())
      .def(
          "register_transfer_plan",
          [](WeightTransferManager& self, uint64_t plan_id,
             const nb::bytes& serialized_plan) {
            absl::string_view payload(serialized_plan.c_str(),
                                      serialized_plan.size());
            nb::gil_scoped_release release;
            std::shared_ptr<const CompiledTransferPlan> plan =
                ValueOrThrow(ParseCompiledTransferPlan(payload));
            ThrowIfError(self.RegisterTransferPlan(plan_id, std::move(plan)));
          },
          nb::arg("plan_id"), nb::arg("serialized_plan"))
      .def(
          "start_transfer",
          [](WeightTransferManager& self,
             const std::vector<std::string>& src_endpoints,
             const std::vector<std::string>& dst_endpoints, uint64_t uuid,
             uint64_t plan_id, double timeout_s) {
            absl::Duration timeout = ValueOrThrow(ParseTimeout(timeout_s));
            nb::gil_scoped_release release;
            ThrowIfError(self.StartTransfer(src_endpoints, dst_endpoints, uuid,
                                            plan_id, timeout));
          },
          nb::arg("src_endpoints"), nb::arg("dst_endpoints"), nb::arg("uuid"),
          nb::arg("plan_id"), nb::arg("timeout_s"))
      .def(
          "wait_transfer",
          [](WeightTransferManager& self,
             const std::vector<std::string>& dst_endpoints, uint64_t uuid,
             double timeout_s) {
            absl::Duration timeout = ValueOrThrow(ParseTimeout(timeout_s));
            nb::gil_scoped_release release;
            ThrowIfError(self.WaitTransfer(dst_endpoints, uuid, timeout));
          },
          nb::arg("dst_endpoints"), nb::arg("uuid"), nb::arg("timeout_s"))
      .def(
          "install_weights",
          [](WeightTransferManager& self,
             const std::vector<std::string>& dst_endpoints, uint64_t uuid,
             double timeout_s) {
            absl::Duration timeout = ValueOrThrow(ParseTimeout(timeout_s));
            nb::gil_scoped_release release;
            ThrowIfError(self.InstallWeights(dst_endpoints, uuid, timeout));
          },
          nb::arg("dst_endpoints"), nb::arg("uuid"), nb::arg("timeout_s"));
}

}  // namespace tpu_raiden::weight_sync

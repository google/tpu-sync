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
#include "xla/tsl/concurrency/future.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"
#include "tpu_sync/proto/transfer_plan.pb.h"
#include "tpu_sync/proto/weight_transfer_service.pb.h"
#include "tpu_sync/weight_sync/job_entity.h"
#include "tpu_sync/weight_sync/weight_transfer_manager.h"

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

constexpr const char* kGrpcCredentialFactoryCapsuleName =
    "tpu_raiden.GrpcCredentialFactory";

std::shared_ptr<GrpcCredentialFactory> ParseCredentialFactory(
    nb::handle credential_factory_obj) {
  if (credential_factory_obj.is_none()) {
    return nullptr;
  }
  if (!PyCapsule_IsValid(credential_factory_obj.ptr(),
                         kGrpcCredentialFactoryCapsuleName)) {
    throw nb::type_error(
        "credential_factory must be None or a PyCapsule named "
        "'tpu_raiden.GrpcCredentialFactory'");
  }
  auto* factory_ptr =
      static_cast<std::shared_ptr<GrpcCredentialFactory>*>(PyCapsule_GetPointer(
          credential_factory_obj.ptr(), kGrpcCredentialFactoryCapsuleName));
  if (factory_ptr == nullptr || *factory_ptr == nullptr) {
    throw nb::value_error(
        "credential_factory capsule contains a null GrpcCredentialFactory");
  }
  return *factory_ptr;
}

absl::StatusOr<WeightTransferManager::TransferMode> ParseTransferMode(
    const std::optional<std::string>& mode) {
  if (!mode.has_value() || *mode == "auto") {
    return WeightTransferManager::TransferMode::kAuto;
  }
  if (*mode == "push") {
    return WeightTransferManager::TransferMode::kPush;
  }
  if (*mode == "pull") {
    return WeightTransferManager::TransferMode::kPull;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown transfer mode '", *mode,
                   "'; expected one of 'auto', 'push', or 'pull'"));
}

absl::StatusOr<WeightTransferManager::Options> BuildOptions(
    int control_port, const std::optional<std::string>& control_backend,
    std::string control_host,
    std::shared_ptr<GrpcCredentialFactory> credential_factory) {
  WeightTransferManager::Options options;
  options.control_host = std::move(control_host);
  options.control_port = control_port;
  options.credential_factory = std::move(credential_factory);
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

absl::StatusOr<::tpu_sync::proto::HostTransferPlan> ParseSingleHostTransferPlan(
    uint64_t plan_id, absl::string_view serialized_plan) {
  ::tpu_sync::proto::FetchTransferPlanResponse proto;
  if (!proto.ParseFromString(serialized_plan)) {
    return absl::InvalidArgumentError(
        "Failed to parse serialized FetchTransferPlanResponse bytes");
  }
  if (proto.plan_id() != plan_id) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FetchTransferPlanResponse plan_id mismatch: key=", plan_id,
        ", plan.plan_id=", proto.plan_id()));
  }
  if (!proto.has_host_plan()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FetchTransferPlanResponse missing host_plan for plan_id=", plan_id));
  }
  return std::move(*proto.mutable_host_plan());
}

nb::object RequireNonStringIterable(nb::object obj, absl::string_view field) {
  if (nb::isinstance<nb::str>(obj) || nb::isinstance<nb::bytes>(obj)) {
    throw nb::type_error(
        absl::StrCat(field, " must be a sequence, not str or bytes").c_str());
  }
  return obj;
}

JobEntity ParseJobEntity(nb::handle obj) {
  std::string job_id = nb::cast<std::string>(obj.attr("job_id"));
  std::vector<JobEntity::Worker> workers;
  nb::object workers_obj =
      RequireNonStringIterable(obj.attr("workers"), "workers");
  for (nb::handle worker_obj : workers_obj) {
    JobEntity::Worker worker;
    worker.control_endpoint =
        nb::cast<std::string>(worker_obj.attr("control_endpoint"));
    nb::object devices_obj =
        RequireNonStringIterable(worker_obj.attr("devices"), "devices");
    for (nb::handle device_obj : devices_obj) {
      JobEntity::Device device;
      device.device_id = nb::cast<int64_t>(device_obj.attr("device_id"));
      nb::object endpoints_obj = RequireNonStringIterable(
          device_obj.attr("data_endpoints"), "data_endpoints");
      for (nb::handle endpoint_obj : endpoints_obj) {
        device.data_endpoints.push_back(nb::cast<std::string>(endpoint_obj));
      }
      worker.devices.push_back(std::move(device));
    }
    workers.push_back(std::move(worker));
  }
  return ValueOrThrow(JobEntity::Create(std::move(job_id), std::move(workers)));
}

std::vector<JobEntity> ParseJobEntities(nb::handle objs) {
  std::vector<JobEntity> entities;
  nb::object entities_obj = RequireNonStringIterable(nb::borrow(objs), "dsts");
  for (nb::handle obj : entities_obj) {
    entities.push_back(ParseJobEntity(obj));
  }
  return entities;
}

std::vector<std::string> ParseBytesSequence(nb::handle objs,
                                            absl::string_view field) {
  std::vector<std::string> payloads;
  nb::object seq_obj = RequireNonStringIterable(nb::borrow(objs), field);
  for (nb::handle item : seq_obj) {
    if (!nb::isinstance<nb::bytes>(item)) {
      throw nb::type_error(
          absl::StrCat(field, " elements must be bytes").c_str());
    }
    nb::bytes payload = nb::borrow<nb::bytes>(item);
    payloads.emplace_back(payload.c_str(), payload.size());
  }
  return payloads;
}

absl::StatusOr<std::vector<::tpu_sync::proto::HostTransferPlan>>
ParseHostTransferPlans(const std::vector<std::string>& payloads,
                       absl::string_view field) {
  std::vector<::tpu_sync::proto::HostTransferPlan> plans;
  plans.reserve(payloads.size());
  for (size_t i = 0; i < payloads.size(); ++i) {
    ::tpu_sync::proto::HostTransferPlan proto;
    if (!proto.ParseFromString(payloads[i])) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Failed to parse serialized HostTransferPlan bytes at ", field, "[",
          i, "]"));
    }
    plans.push_back(std::move(proto));
  }
  return plans;
}

}  // namespace

NB_MODULE(_weight_transfer_manager, m) {
  nb::set_leak_warnings(false);

  nb::class_<WeightTransferManager>(m, "WeightTransferManager")
      .def(nb::new_([](int control_port,
                       std::optional<std::string> control_backend,
                       std::string control_host,
                       nb::object credential_factory) {
             std::shared_ptr<GrpcCredentialFactory> parsed_credentials =
                 ParseCredentialFactory(credential_factory);
             WeightTransferManager::Options options = ValueOrThrow(BuildOptions(
                 control_port, control_backend, std::move(control_host),
                 std::move(parsed_credentials)));
             nb::gil_scoped_release release;
             return ValueOrThrow(
                 WeightTransferManager::Create(std::move(options)));
           }),
           nb::arg("control_port") = 0, nb::arg("control_backend") = nb::none(),
           nb::arg("control_host") = "127.0.0.1",
           nb::arg("credential_factory") = nb::none())
      .def(
          "start",
          [](WeightTransferManager& self) {
            return ValueOrThrow(self.Start());
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("controller_address",
                   &WeightTransferManager::controller_address)
      .def("shutdown", &WeightTransferManager::Shutdown,
           nb::call_guard<nb::gil_scoped_release>())
      .def(
          "register_transfer_plan",
          [](WeightTransferManager& self, uint64_t plan_id,
             const nb::bytes& serialized_plan) {
            absl::string_view payload(serialized_plan.c_str(),
                                      serialized_plan.size());
            nb::gil_scoped_release release;
            ::tpu_sync::proto::HostTransferPlan host_plan =
                ValueOrThrow(ParseSingleHostTransferPlan(plan_id, payload));
            ThrowIfError(
                self.RegisterHostTransferPlan(plan_id, std::move(host_plan)));
          },
          nb::arg("plan_id"), nb::arg("serialized_plan"))
      .def(
          "register_transfer_plan",
          [](WeightTransferManager& self, uint64_t plan_id,
             nb::handle send_plans_obj, nb::handle recv_plans_obj) {
            std::vector<std::string> serialized_sends =
                ParseBytesSequence(send_plans_obj, "send_plans");
            std::vector<std::string> serialized_recvs =
                ParseBytesSequence(recv_plans_obj, "recv_plans");
            nb::gil_scoped_release release;
            std::vector<::tpu_sync::proto::HostTransferPlan> send_plans =
                ValueOrThrow(
                    ParseHostTransferPlans(serialized_sends, "send_plans"));
            std::vector<::tpu_sync::proto::HostTransferPlan> recv_plans =
                ValueOrThrow(
                    ParseHostTransferPlans(serialized_recvs, "recv_plans"));
            ThrowIfError(self.RegisterTransferPlan(
                plan_id, std::move(send_plans), std::move(recv_plans)));
          },
          nb::arg("plan_id"), nb::arg("send_plans"), nb::arg("recv_plans"))
      .def(
          "start_transfer",
          [](WeightTransferManager& self, nb::handle src_obj,
             nb::handle dsts_obj, uint64_t uuid, uint64_t plan_id,
             double timeout_s, std::optional<std::string> mode) {
            JobEntity src = ParseJobEntity(src_obj);
            std::vector<JobEntity> dsts = ParseJobEntities(dsts_obj);
            absl::Duration timeout = ValueOrThrow(ParseTimeout(timeout_s));
            WeightTransferManager::TransferMode transfer_mode =
                ValueOrThrow(ParseTransferMode(mode));
            nb::gil_scoped_release release;
            ThrowIfError(self.StartTransfer(src, dsts, uuid, plan_id, timeout,
                                            transfer_mode)
                             .Await());
          },
          nb::arg("src"), nb::arg("dsts"), nb::arg("uuid"), nb::arg("plan_id"),
          nb::arg("timeout_s"), nb::arg("mode") = nb::none())
      .def(
          "wait_transfer",
          [](WeightTransferManager& self, nb::handle dsts_obj, uint64_t uuid,
             double timeout_s) {
            std::vector<JobEntity> dsts = ParseJobEntities(dsts_obj);
            absl::Duration timeout = ValueOrThrow(ParseTimeout(timeout_s));
            nb::gil_scoped_release release;
            ThrowIfError(self.WaitTransfer(dsts, uuid, timeout));
          },
          nb::arg("dsts"), nb::arg("uuid"), nb::arg("timeout_s"))
      .def(
          "install_weights",
          [](WeightTransferManager& self, nb::handle dsts_obj, uint64_t uuid,
             double timeout_s) {
            std::vector<JobEntity> dsts = ParseJobEntities(dsts_obj);
            absl::Duration timeout = ValueOrThrow(ParseTimeout(timeout_s));
            nb::gil_scoped_release release;
            ThrowIfError(self.InstallWeights(dsts, uuid, timeout).Await());
          },
          nb::arg("dsts"), nb::arg("uuid"), nb::arg("timeout_s"));
}

}  // namespace tpu_raiden::weight_sync

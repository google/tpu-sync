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

#include "tpu_sync/common/control_pipe/control_pipe.h"

#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"

namespace tpu_raiden {

absl::StatusOr<std::unique_ptr<ControlPipe>> ControlPipe::Create(
    std::unique_ptr<ControlPipeClient> client,
    std::unique_ptr<ControlPipeServer> server) {
  if (client == nullptr) {
    return absl::InvalidArgumentError("ControlPipe client must not be null");
  }
  if (server == nullptr) {
    return absl::InvalidArgumentError("ControlPipe server must not be null");
  }
  if (client->backend_type() != server->backend_type()) {
    return absl::InvalidArgumentError(
        absl::StrCat("ControlPipe client backend '",
                     ControlPipeBackendTypeName(client->backend_type()),
                     "' does not match server backend '",
                     ControlPipeBackendTypeName(server->backend_type()), "'"));
  }
  return std::unique_ptr<ControlPipe>(
      new ControlPipe(std::move(client), std::move(server)));
}

ControlPipe::ControlPipe(std::unique_ptr<ControlPipeClient> client,
                         std::unique_ptr<ControlPipeServer> server)
    : client_(std::move(client)), server_(std::move(server)) {}

ControlPipe::~ControlPipe() { server_->Stop(); }

ControlPipeClient* ControlPipe::client() { return client_.get(); }

ControlPipeServer* ControlPipe::server() { return server_.get(); }

}  // namespace tpu_raiden

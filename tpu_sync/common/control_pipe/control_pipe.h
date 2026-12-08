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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_COMMON_CONTROL_PIPE_CONTROL_PIPE_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_COMMON_CONTROL_PIPE_CONTROL_PIPE_H_

#include <memory>

#include "absl/status/statusor.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_server.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/platform/grpc_credential_factory.h"

namespace tpu_raiden {

// Encapsulates a host's outbound ControlPipeClient and inbound
// ControlPipeServer behind a single control-plane owner.
//
// Supports two-phase teardown: callers can call server()->Stop() to stop
// inbound RPC handling and drain in-flight handlers while keeping client()
// alive for outbound RPCs; destruction stops and destroys server() before
// destroying client().
class ControlPipe {
 public:
  // Creates a ControlPipe owning non-null |client| and |server| with matching
  // backend types.
  static absl::StatusOr<std::unique_ptr<ControlPipe>> Create(
      std::unique_ptr<ControlPipeClient> client,
      std::unique_ptr<ControlPipeServer> server);

  // Stops the inbound server (draining in-flight handlers) before destroying
  // the outbound client.
  ~ControlPipe();

  ControlPipe(const ControlPipe&) = delete;
  ControlPipe& operator=(const ControlPipe&) = delete;

  // Non-owning accessors valid for the lifetime of this ControlPipe.
  ControlPipeClient* client();
  ControlPipeServer* server();

 private:
  ControlPipe(std::unique_ptr<ControlPipeClient> client,
              std::unique_ptr<ControlPipeServer> server);

  // |client_| is declared before |server_| so reverse destruction order always
  // destroys |server_| before |client_|.
  std::unique_ptr<ControlPipeClient> client_;
  std::unique_ptr<ControlPipeServer> server_;
};

// Creates a gRPC-backed ControlPipe (forcing config.backend_type = kGrpc).
// Shares |credential_factory| between client and server (defaults to
// CreateGrpcCredentialFactory() when nullptr).
absl::StatusOr<std::unique_ptr<ControlPipe>> CreateGrpcControlPipe(
    ControlPipeConfig config = {},
    std::shared_ptr<GrpcCredentialFactory> credential_factory = nullptr);

}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_COMMON_CONTROL_PIPE_CONTROL_PIPE_H_

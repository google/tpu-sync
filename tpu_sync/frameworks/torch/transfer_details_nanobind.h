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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TRANSFER_DETAILS_NANOBIND_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TRANSFER_DETAILS_NANOBIND_H_

#include <string>

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "nanobind/stl/vector.h"  // IWYU pragma: keep
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"

namespace tpu_raiden {
namespace torch_bindings {

// Serializes `CompleteReadResult` into `(sent, received, failed, details)`
// where `details` maps `req_id` to a dict of populated `TransferDetails` fields
// matching `SettledTransfer`. Unset fields and empty phase vectors are omitted.
inline nanobind::tuple CompleteReadResultToPyTuple(
    const CompleteReadResult& completions) {
  namespace nb = nanobind;
  // Error messages may contain raw bytes from a remote peer. Because completion
  // reports have already been drained, escape invalid UTF-8 sequences rather
  // than raising UnicodeDecodeError.
  auto to_py_str = [](const std::string& str) {
    return nb::steal<nb::str>(PyUnicode_DecodeUTF8(
        str.data(), static_cast<Py_ssize_t>(str.size()), "backslashreplace"));
  };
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
    if (detail.phases.has_value() && !detail.phases->empty()) {
      nb::dict phases_dict;
      for (const TransferPhaseTiming& phase : *detail.phases) {
        phases_dict[nb::str(phase.name.data(), phase.name.size())] =
            nb::make_tuple(phase.start_offset_ns, phase.end_offset_ns);
      }
      fields["phases"] = phases_dict;
    }
    details[nb::str(req_id.data(), req_id.size())] = fields;
  }
  return nb::make_tuple(completions.sent, completions.received,
                        completions.failed, details);
}

}  // namespace torch_bindings
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_FRAMEWORKS_TORCH_TRANSFER_DETAILS_NANOBIND_H_

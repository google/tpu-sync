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

#include <string>
#include <vector>

#include "nanobind/nanobind.h"
#include "tpu_sync/frameworks/torch/transfer_details_nanobind.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"

namespace nb = nanobind;

NB_MODULE(_transfer_details_nanobind_test_ext, m) {
  m.def("make_sample_complete_read", []() {
    tpu_raiden::CompleteReadResult result;
    result.sent = {"sent", "empty_phases"};
    result.received = {"received"};
    result.failed = {"failed"};

    tpu_raiden::TransferDetails sent;
    sent.completed_ns = 1000;
    sent.elapsed_ns = 500;
    sent.phases = std::vector<tpu_raiden::TransferPhaseTiming>{
        {"staging", 0, 50},
        {"d2h", 50, 300},
        {"push", 100, 500},
    };
    result.details["sent"] = sent;

    tpu_raiden::TransferDetails empty_phases;
    empty_phases.completed_ns = 1100;
    empty_phases.elapsed_ns = 0;
    empty_phases.phases = std::vector<tpu_raiden::TransferPhaseTiming>{};
    result.details["empty_phases"] = empty_phases;

    tpu_raiden::TransferDetails received;
    received.completed_ns = 1200;
    received.elapsed_ns = 300;
    received.phases = std::vector<tpu_raiden::TransferPhaseTiming>{
        {"receive", 0, 200},
        {"h2d", 50, 300},
    };
    result.details["received"] = received;

    tpu_raiden::TransferDetails failed;
    failed.code = "INTERNAL";
    failed.reason = std::string("copy failed\xff", 12);
    result.details["failed"] = failed;

    return tpu_raiden::torch_bindings::CompleteReadResultToPyTuple(result);
  });
}

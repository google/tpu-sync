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

#include "tpu_sync/kv_cache_offload/backends/backend.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/statusor.h"
#include "tpu_sync/kv_cache_offload/backends/storage/posix_backend.h"

namespace tpu_raiden {
namespace kv_cache {
namespace backends {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::tpu_raiden::kv_cache::backends::storage::PosixKVCacheStoreBackend;
using ::tpu_raiden::kv_cache::backends::storage::PosixPathMapper;

// Minimal KVBackend that leaves Direct Storage hooks at their defaults.
class StubKVBackend : public KVBackend {
 public:
  std::string name() const override { return "stub"; }
  void WriteAsync(const BlockKey&, absl::Span<const HostBufferDescriptor>,
                  size_t, std::function<void(absl::Status)> cb) override {
    if (cb) cb(absl::OkStatus());
  }
  void ReadAsync(const BlockKey&, absl::Span<const HostBufferDescriptor>,
                 size_t, std::function<void(absl::Status)> cb) override {
    if (cb) cb(absl::OkStatus());
  }
  void BatchExistsAsync(
      absl::Span<const BlockKey>,
      std::function<void(std::vector<absl::StatusOr<bool>>)> cb) override {
    if (cb) cb({});
  }
};

class DirectStubKVBackend : public StubKVBackend {
 public:
  bool SupportsDirectStorage() const override { return true; }
};

TEST(HostBufferDescriptorTest, DefaultValues) {
  HostBufferDescriptor desc;
  EXPECT_EQ(desc.ptr, nullptr);
  EXPECT_EQ(desc.size, 0);
  EXPECT_EQ(desc.fd, -1);
  EXPECT_EQ(desc.offset, 0);
}

TEST(DeviceBufferDescriptorTest, DefaultValues) {
  DeviceBufferDescriptor desc;
  EXPECT_EQ(desc.size, 0);
  EXPECT_EQ(desc.fd, -1);
  EXPECT_EQ(desc.offset, 0);
}

TEST(KVBackendDirectStorageTest, DefaultsReturnFalseAndUnimplemented) {
  StubKVBackend backend;
  EXPECT_FALSE(backend.SupportsDirectStorage());
  EXPECT_THAT(backend.RegisterDeviceMemory({}),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("stub")));

  absl::Status write_status;
  backend.WriteDeviceAsync(BlockKey{}, {},
                           [&](absl::Status s) { write_status = s; });
  EXPECT_THAT(write_status,
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("stub")));
  backend.WriteDeviceAsync(BlockKey{}, {}, /*callback=*/nullptr);

  absl::Status read_status;
  backend.ReadDeviceAsync(BlockKey{}, {},
                          [&](absl::Status s) { read_status = s; });
  EXPECT_THAT(read_status,
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("stub")));
  backend.ReadDeviceAsync(BlockKey{}, {}, /*callback=*/nullptr);
}

TEST(PosixKVCacheStoreBackendTest, ForwardsSupportsDirectStorage) {
  PosixKVCacheStoreBackend empty(/*storage_backend=*/nullptr);
  EXPECT_FALSE(empty.SupportsDirectStorage());

  PosixKVCacheStoreBackend staged(std::make_shared<StubKVBackend>());
  EXPECT_FALSE(staged.SupportsDirectStorage());

  PosixKVCacheStoreBackend direct(std::make_shared<DirectStubKVBackend>());
  EXPECT_TRUE(direct.SupportsDirectStorage());
}

TEST(PosixPathMapperTest, MapKeyDefaultOptions) {
  PosixPathMapper mapper("/tmp/kv_cache", "llama_70b",
                         ParallelismConfig{.tp_size = 8, .tp_rank = 2});
  EXPECT_EQ(mapper.tp_size(), 8);

  TF_ASSERT_OK_AND_ASSIGN(BlockKey key, mapper.MapKey("abc123hash"));
  EXPECT_EQ(key.block_hash, "abc123hash");
  EXPECT_EQ(key.resolved_key,
            "/tmp/kv_cache/llama_70b/tp8_r2/d24/f6/61626331323368617368.bin");
  EXPECT_EQ(key.offset, 0);
  EXPECT_EQ(key.size, 0);
}

TEST(PosixPathMapperTest, MapKeyCustomOptions) {
  PosixPathMapper mapper("/tmp/kv_cache", "llama_70b",
                         ParallelismConfig{.tp_size = 8, .tp_rank = 2});

  KeyMappingOptions options;
  options.parallelism.tp_size = 16;
  options.parallelism.tp_rank = 5;

  TF_ASSERT_OK_AND_ASSIGN(BlockKey key, mapper.MapKey("custom_hash", options));
  EXPECT_EQ(key.block_hash, "custom_hash");
  EXPECT_EQ(
      key.resolved_key,
      "/tmp/kv_cache/llama_70b/tp16_r5/3e3/35/637573746f6d5f68617368.bin");
  EXPECT_EQ(key.offset, 0);
  EXPECT_EQ(key.size, 0);
}

TEST(PosixPathMapperTest, MapKeyRejectsEmptyHash) {
  PosixPathMapper mapper("/tmp/kv_cache", "llama_70b",
                         ParallelismConfig{.tp_size = 8, .tp_rank = 2});

  EXPECT_THAT(mapper.MapKey(""), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PosixPathMapperTest, GetParentDir) {
  EXPECT_EQ(PosixPathMapper::GetParentDir("/a/b/c/d.bin"), "/a/b/c");
  EXPECT_EQ(PosixPathMapper::GetParentDir("/root_dir"), "");
  EXPECT_EQ(PosixPathMapper::GetParentDir("relative_no_slash"), "");
}

}  // namespace
}  // namespace backends
}  // namespace kv_cache
}  // namespace tpu_raiden

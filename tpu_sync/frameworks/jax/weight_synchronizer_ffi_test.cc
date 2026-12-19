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

#include "tpu_sync/frameworks/jax/weight_synchronizer_ffi.h"

#include <arpa/inet.h>
#include <netinet/in.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "tpu_sync/core/tpu_utils.h"
#include "tpu_sync/frameworks/jax/weight_synchronizer_ffi_internal.h"
#include "tpu_sync/telemetry/metrics_api.h"
#include "tpu_sync/transport/block_transport_delegate.h"
#include "tpu_sync/weight_sync/delta/segment_format.h"
#include "tpu_sync/weight_sync/delta/segment_reader.h"
#include "tpu_sync/weight_sync/weight_synchronizer_base.h"

namespace tpu_raiden {
namespace weight_sync {
namespace {

// Keep ffi buffers alive during test scope
struct FfiBufferFixture {
  XLA_FFI_Buffer ffi_buf;
  std::vector<int64_t> dims;

  FfiBufferFixture(XLA_FFI_DataType dtype, void* data,
                   std::vector<int64_t> dimensions)
      : dims(dimensions) {
    ffi_buf.struct_size = sizeof(XLA_FFI_Buffer);
    ffi_buf.extension_start = nullptr;
    ffi_buf.dtype = dtype;
    ffi_buf.data = data;
    ffi_buf.rank = dims.size();
    ffi_buf.dims = dims.data();
  }

  xla::ffi::AnyBuffer AsAnyBuffer() { return xla::ffi::AnyBuffer(&ffi_buf); }
};

// Returns the standard-FFI instance registered for |shard_idx|.
WeightSynchronizerBase* StandardWs(int32_t shard_idx) {
  return WeightSynchronizerFfiManager::Default().GetSynchronizerForShard(
      shard_idx);
}

class WeightSynchronizerFfiTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Ensure Host platform is registered and active
    auto platform = stream_executor::PlatformManager::PlatformWithName("Host");
    ASSERT_TRUE(platform.ok())
        << "Host Platform must be available on CPU sandboxes";
  }

  void TearDown() override {
    // Clean up global registry between tests
    WeightSynchronizerFfiManager::Default().Clear(/*delete_instances=*/true);
    ClearSharedWsMap();
  }
};

enum class FfiType { kInit, kInitAndD2h };

class WeightSynchronizerFfiParamTest : public WeightSynchronizerFfiTest,
                                       public ::testing::WithParamInterface<FfiType> {
 protected:
  xla::ffi::Error CallInit(xla::ffi::AnyBuffer x,
                           xla::ffi::AnyBuffer shard_idx_buf,
                           xla::ffi::AnyBuffer slice_byte_sizes_buf,
                           int32_t local_port, int32_t parallelism,
                           int32_t num_layers,
                           xla::ffi::Result<xla::ffi::AnyBuffer> out,
                           int32_t listener_port = 0, int32_t num_shards = 1) {
    if (GetParam() == FfiType::kInit) {
      return TriggerWeightSynchronizerInitImpl(
          x, shard_idx_buf, slice_byte_sizes_buf, local_port, parallelism,
          num_layers, listener_port, num_shards, out);
    } else {
      std::vector<xla::ffi::AnyBuffer> jax_arrays = {x};
      return TriggerWeightSynchronizerInitAndD2hHelper(
          shard_idx_buf, slice_byte_sizes_buf, jax_arrays, local_port,
          parallelism, num_layers, listener_port, num_shards, out);
    }
  }
};

TEST_P(WeightSynchronizerFfiParamTest, TriggerWSInitSucceeds) {
  int32_t shard_idx = 0;
  FfiBufferFixture shard_idx_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});

  std::vector<int32_t> anchor(256);
  for (int i = 0; i < 256; ++i) anchor[i] = i + 1;
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, anchor.data(), {256});

  xla::ffi::AnyBuffer x = anchor_fixture.AsAnyBuffer();
  xla::ffi::AnyBuffer shard_idx_buf = shard_idx_fixture.AsAnyBuffer();

  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  int32_t local_port = 0;  // Allocate dynamic free port
  int32_t parallelism = 1;
  int32_t num_layers = 1;

  // Output buffer for IP (16 bytes) and port (4 bytes) -> 20 bytes -> 5 int32
  std::vector<int32_t> out_data(5, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {5});
  xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

  xla::ffi::Error err = CallInit(x, shard_idx_buf, slice_byte_sizes_buf,
                                 local_port, parallelism, num_layers, out);

  EXPECT_TRUE(err.success()) << "WS Init failed: " << err.message();
  EXPECT_NE(StandardWs(0), nullptr);
  EXPECT_NE(g_streams[0], nullptr);

  // Verify output contains some IP (can be all zeros if no external IP, but
  // port should be > 0)
  int32_t port = out_data[4];
  EXPECT_GT(port, 0) << "Assigned port should be positive";
  VLOG(1) << "Assigned port: " << port;
}

TEST_F(WeightSynchronizerFfiTest, TriggerMultiH2DSucceeds) {
  // 1. Initialize WeightSynchronizer
  int32_t shard_idx = 0;
  FfiBufferFixture shard_idx_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  xla::ffi::AnyBuffer shard_idx_buf = shard_idx_fixture.AsAnyBuffer();

  // We will have 2 layers, each of size 1024 bytes (256 int32)
  std::vector<int32_t> slice_byte_sizes = {1024, 1024};
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, slice_byte_sizes.data(),
                                 {2});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  // Anchor is not really used in Init (Host mode) except to pass to
  // TriggerWSInit We can just pass dummy anchor
  std::vector<int32_t> dummy_anchor(1);
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, dummy_anchor.data(),
                                  {1});
  xla::ffi::AnyBuffer x = anchor_fixture.AsAnyBuffer();

  // Output buffer for Init
  std::vector<int32_t> out_data(6, 0);  // Use 6 to get listener_port too
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
  xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

  xla::ffi::Error err = TriggerWeightSynchronizerInitImpl(
      x, shard_idx_buf, slice_byte_sizes_buf,
      /*local_port=*/0, /*parallelism=*/1, /*num_layers=*/2,
      /*listener_port=*/0, /*num_shards=*/1, out);
  ASSERT_TRUE(err.success()) << "Init failed: " << err.message();

  WeightSynchronizerBase* ws = StandardWs(shard_idx);
  ASSERT_NE(ws, nullptr);

  // 2. Populate Host Staging Buffers with dummy data
  // Layer 0: [0, 1, 2, ... 255]
  // Layer 1: [256, 257, ... 511]
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf_0,
                       ws->GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(absl::Span<uint8_t> host_buf_1,
                       ws->GetHostBufferWithLocalIndex(1, 0).Await());
  ASSERT_GE(host_buf_0.size(), 1024);
  ASSERT_GE(host_buf_1.size(), 1024);
  uint8_t* host_ptr_0 = host_buf_0.data();
  uint8_t* host_ptr_1 = host_buf_1.data();

  std::vector<int32_t> src_data_0(256);
  std::vector<int32_t> src_data_1(256);
  for (int i = 0; i < 256; ++i) {
    src_data_0[i] = i;
    src_data_1[i] = i + 256;
  }
  std::memcpy(host_ptr_0, src_data_0.data(), 1024);
  std::memcpy(host_ptr_1, src_data_1.data(), 1024);

  // 3. Prepare Output Buffers for H2D
  std::vector<int32_t> dst_data_0(256, 0);
  std::vector<int32_t> dst_data_1(256, 0);
  FfiBufferFixture dst_fixture_0(XLA_FFI_DataType_S32, dst_data_0.data(),
                                 {256});
  FfiBufferFixture dst_fixture_1(XLA_FFI_DataType_S32, dst_data_1.data(),
                                 {256});

  XLA_FFI_Buffer ffi_buf_0 = dst_fixture_0.ffi_buf;
  XLA_FFI_Buffer ffi_buf_1 = dst_fixture_1.ffi_buf;

  XLA_FFI_RetType types[] = {XLA_FFI_RetType_BUFFER, XLA_FFI_RetType_BUFFER};
  void* rets_ptrs[] = {&ffi_buf_0, &ffi_buf_1};

  XLA_FFI_Rets rets;
  rets.struct_size = sizeof(XLA_FFI_Rets);
  rets.extension_start = nullptr;
  rets.size = 2;
  rets.types = types;
  rets.rets = rets_ptrs;

  xla::ffi::RemainingRets remaining_rets(&rets, 0);

  // 4. Call TriggerMultiH2DImpl
  err = TriggerMultiH2DImpl(shard_idx_buf, remaining_rets);
  EXPECT_TRUE(err.success()) << "MultiH2D failed: " << err.message();

  // 5. Verify data was copied
  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(dst_data_0[i], src_data_0[i])
        << "Mismatch at layer 0 index " << i;
    EXPECT_EQ(dst_data_1[i], src_data_1[i])
        << "Mismatch at layer 1 index " << i;
  }
}

TEST_F(WeightSynchronizerFfiTest, MultiShardGetLocalSlotAndGlobalShardIndices) {
  // Test scenario simulating Host 1 with global shards 8 and 9 sharing
  // listener_port=10019
  int32_t shard_idx_8 = 8;
  int32_t shard_idx_9 = 9;
  FfiBufferFixture shard_8_fixture(XLA_FFI_DataType_S32, &shard_idx_8, {1});
  FfiBufferFixture shard_9_fixture(XLA_FFI_DataType_S32, &shard_idx_9, {1});
  xla::ffi::AnyBuffer shard_8_buf = shard_8_fixture.AsAnyBuffer();
  xla::ffi::AnyBuffer shard_9_buf = shard_9_fixture.AsAnyBuffer();

  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  std::vector<int32_t> dummy_anchor(1);
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, dummy_anchor.data(),
                                  {1});
  xla::ffi::AnyBuffer x = anchor_fixture.AsAnyBuffer();

  std::vector<int32_t> out_data_8(6, 0);
  std::vector<int32_t> out_data_9(6, 0);
  FfiBufferFixture out_fixture_8(XLA_FFI_DataType_S32, out_data_8.data(), {6});
  FfiBufferFixture out_fixture_9(XLA_FFI_DataType_S32, out_data_9.data(), {6});
  xla::ffi::Result<xla::ffi::AnyBuffer> out_8 = out_fixture_8.AsAnyBuffer();
  xla::ffi::Result<xla::ffi::AnyBuffer> out_9 = out_fixture_9.AsAnyBuffer();

  int32_t listener_port = 10019;
  int32_t num_shards = 2;

  // 1. Initialize Shard 8
  xla::ffi::Error err8 = TriggerWeightSynchronizerInitImpl(
      x, shard_8_buf, slice_byte_sizes_buf,
      /*local_port=*/0, /*parallelism=*/1, /*num_layers=*/1, listener_port,
      num_shards, out_8);
  ASSERT_TRUE(err8.success()) << err8.message();

  // 2. Initialize Shard 9
  xla::ffi::Error err9 = TriggerWeightSynchronizerInitImpl(
      x, shard_9_buf, slice_byte_sizes_buf,
      /*local_port=*/0, /*parallelism=*/1, /*num_layers=*/1, listener_port,
      num_shards, out_9);
  ASSERT_TRUE(err9.success()) << err9.message();

  // Both shards should share the exact same underlying WeightSynchronizerBase
  // instance
  WeightSynchronizerBase* ws8 = StandardWs(8);
  WeightSynchronizerBase* ws9 = StandardWs(9);
  ASSERT_NE(ws8, nullptr);
  ASSERT_EQ(ws8, ws9);

  // Global shard indices should be 8 and 9
  EXPECT_EQ(ws8->global_shard_index(0), 8);
  EXPECT_EQ(ws8->global_shard_index(1), 9);

  // Staging buffer pointers for shard 8 (slot 0) and shard 9 (slot 1) must be
  // distinct
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf8,
      std::as_const(*ws8).GetHostBufferWithLocalIndex(0, 0).Await());
  TF_ASSERT_OK_AND_ASSIGN(
      absl::Span<const uint8_t> buf9,
      std::as_const(*ws9).GetHostBufferWithLocalIndex(0, 1).Await());
  EXPECT_NE(buf8.data(), buf9.data());
}

TEST_F(WeightSynchronizerFfiTest, MultiNumaFourShardsInitAndD2hTest) {
  // Simulating Worker 1 in a multi-NUMA setup owning global shards 4, 5, 6, 7
  // with num_shards = 4 sharing listener_port = 10020
  const int32_t kNumShards = 4;
  const int32_t kBaseShard = 4;
  const int32_t kNumLayers = 2;
  const int32_t kSliceElements = 256;
  const int32_t kSliceByteSize = kSliceElements * sizeof(int32_t);
  const int32_t kListenerPort = 10020;

  std::vector<int32_t> slice_byte_sizes = {kSliceByteSize, kSliceByteSize};
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, slice_byte_sizes.data(),
                                 {kNumLayers});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  // Create unique source data for each shard and layer
  std::vector<std::vector<std::vector<int32_t>>> shard_layer_data(
      kNumShards, std::vector<std::vector<int32_t>>(
                      kNumLayers, std::vector<int32_t>(kSliceElements)));

  for (int s = 0; s < kNumShards; ++s) {
    for (int l = 0; l < kNumLayers; ++l) {
      for (int i = 0; i < kSliceElements; ++i) {
        shard_layer_data[s][l][i] = (s + kBaseShard) * 1000 + l * 100 + i;
      }
    }
  }

  // Execute InitAndD2h for each of the 4 shards
  for (int s = 0; s < kNumShards; ++s) {
    int32_t global_shard = kBaseShard + s;
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<FfiBufferFixture> anchor_fixtures;
    std::vector<xla::ffi::AnyBuffer> jax_arrays;
    anchor_fixtures.reserve(kNumLayers);
    jax_arrays.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      anchor_fixtures.emplace_back(XLA_FFI_DataType_S32,
                                   shard_layer_data[s][l].data(),
                                   std::vector<int64_t>{kSliceElements});
      jax_arrays.push_back(anchor_fixtures.back().AsAnyBuffer());
    }

    std::vector<int32_t> out_data(6, 0);
    FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
    xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

    xla::ffi::Error err = TriggerWeightSynchronizerInitAndD2hHelper(
        shard_buf, slice_byte_sizes_buf, jax_arrays,
        /*local_port=*/0, /*parallelism=*/1, kNumLayers, kListenerPort,
        kNumShards, out);
    ASSERT_TRUE(err.success()) << "InitAndD2h failed for shard " << global_shard
                               << ": " << err.message();
  }

  // Verify all 4 global shards share the same synchronizer instance
  WeightSynchronizerBase* ws = StandardWs(kBaseShard);
  ASSERT_NE(ws, nullptr);
  for (int s = 1; s < kNumShards; ++s) {
    EXPECT_EQ(StandardWs(kBaseShard + s), ws);
  }

  // Verify global shard indices are mapped to slots 0, 1, 2, 3
  for (int s = 0; s < kNumShards; ++s) {
    EXPECT_EQ(ws->global_shard_index(s), kBaseShard + s);
  }

  // Verify that D2H wrote the exact shard data into the corresponding host slot
  for (int s = 0; s < kNumShards; ++s) {
    for (int l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> host_buf,
          std::as_const(*ws).GetHostBufferWithLocalIndex(l, s).Await());
      ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
      const int32_t* host_data =
          reinterpret_cast<const int32_t*>(host_buf.data());
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(host_data[i], shard_layer_data[s][l][i])
            << "Mismatch at shard " << (kBaseShard + s) << " (slot " << s
            << "), layer " << l << ", index " << i;
      }
    }
  }

  // Verify H2D roundtrip for each shard
  for (int s = 0; s < kNumShards; ++s) {
    int32_t global_shard = kBaseShard + s;
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<std::vector<int32_t>> dst_data(
        kNumLayers, std::vector<int32_t>(kSliceElements, 0));
    std::vector<FfiBufferFixture> dst_fixtures;
    dst_fixtures.reserve(kNumLayers);
    std::vector<XLA_FFI_Buffer> ffi_bufs;
    ffi_bufs.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      dst_fixtures.emplace_back(XLA_FFI_DataType_S32, dst_data[l].data(),
                                std::vector<int64_t>{kSliceElements});
      ffi_bufs.push_back(dst_fixtures.back().ffi_buf);
    }

    std::vector<XLA_FFI_RetType> types(kNumLayers, XLA_FFI_RetType_BUFFER);
    std::vector<void*> rets_ptrs(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      rets_ptrs[l] = &ffi_bufs[l];
    }

    XLA_FFI_Rets rets;
    rets.struct_size = sizeof(XLA_FFI_Rets);
    rets.extension_start = nullptr;
    rets.size = kNumLayers;
    rets.types = types.data();
    rets.rets = rets_ptrs.data();

    xla::ffi::RemainingRets remaining_rets(&rets, 0);
    xla::ffi::Error err = TriggerMultiH2DImpl(shard_buf, remaining_rets);
    EXPECT_TRUE(err.success()) << "MultiH2D failed for shard " << global_shard
                               << ": " << err.message();

    for (int l = 0; l < kNumLayers; ++l) {
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(dst_data[l][i], shard_layer_data[s][l][i])
            << "H2D mismatch at shard " << global_shard << ", layer " << l
            << ", index " << i;
      }
    }
  }
}

TEST_F(WeightSynchronizerFfiTest, InitAndD2hBatchesMoreThan128LayersCleanly) {
  constexpr int kNumLayers = 300;
  constexpr int kSliceElements = 16;
  constexpr int32_t kSliceByteSize = kSliceElements * sizeof(int32_t);
  constexpr int32_t kGlobalShard = 0;

  std::vector<int32_t> slice_byte_sizes(kNumLayers, kSliceByteSize);
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, slice_byte_sizes.data(),
                                 {kNumLayers});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  std::vector<std::vector<int32_t>> layer_data(
      kNumLayers, std::vector<int32_t>(kSliceElements));
  for (int l = 0; l < kNumLayers; ++l) {
    for (int i = 0; i < kSliceElements; ++i) {
      layer_data[l][i] = l * 100 + i;
    }
  }

  int32_t global_shard = kGlobalShard;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});
  xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

  std::vector<FfiBufferFixture> anchor_fixtures;
  std::vector<xla::ffi::AnyBuffer> jax_arrays;
  anchor_fixtures.reserve(kNumLayers);
  jax_arrays.reserve(kNumLayers);
  for (int l = 0; l < kNumLayers; ++l) {
    anchor_fixtures.emplace_back(XLA_FFI_DataType_S32, layer_data[l].data(),
                                 std::vector<int64_t>{kSliceElements});
    jax_arrays.push_back(anchor_fixtures.back().AsAnyBuffer());
  }

  std::vector<int32_t> out_data(6, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
  xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

  xla::ffi::Error err = TriggerWeightSynchronizerInitAndD2hHelper(
      shard_buf, slice_byte_sizes_buf, jax_arrays,
      /*local_port=*/0, /*parallelism=*/1, kNumLayers, /*listener_port=*/0,
      /*num_shards=*/1, out);
  ASSERT_TRUE(err.success()) << "InitAndD2h failed: " << err.message();

  WeightSynchronizerBase* ws = StandardWs(kGlobalShard);
  ASSERT_NE(ws, nullptr);
  for (int l = 0; l < kNumLayers; ++l) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> host_buf,
                         std::as_const(*ws)
                             .GetHostBufferWithLocalIndex(l, /*local_slot=*/0)
                             .Await());
    ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
    const int32_t* host_data =
        reinterpret_cast<const int32_t*>(host_buf.data());
    for (int i = 0; i < kSliceElements; ++i) {
      EXPECT_EQ(host_data[i], layer_data[l][i])
          << "Mismatch at layer " << l << ", index " << i;
    }
  }
}
TEST_F(WeightSynchronizerFfiTest, TriggerMultiD2HChunksWithStartLayerIdx) {
  constexpr int kNumLayers = 6;
  constexpr int kChunkSize = 3;
  constexpr int kSliceElements = 16;
  constexpr int32_t kSliceByteSize = kSliceElements * sizeof(int32_t);
  constexpr int32_t kGlobalShard = 0;

  std::vector<int32_t> slice_byte_sizes(kNumLayers, kSliceByteSize);
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, slice_byte_sizes.data(),
                                 {kNumLayers});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  std::vector<std::vector<int32_t>> layer_data(
      kNumLayers, std::vector<int32_t>(kSliceElements));
  for (int l = 0; l < kNumLayers; ++l) {
    for (int i = 0; i < kSliceElements; ++i) {
      layer_data[l][i] = l * 100 + i;
    }
  }

  int32_t global_shard = kGlobalShard;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});
  xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

  FfiBufferFixture anchor0_fixture(XLA_FFI_DataType_S32, layer_data[0].data(),
                                   {kSliceElements});
  std::vector<int32_t> out_data(6, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
  xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

  ASSERT_TRUE(TriggerWeightSynchronizerInitImpl(
                  anchor0_fixture.AsAnyBuffer(), shard_buf,
                  slice_byte_sizes_buf,
                  /*local_port=*/0, /*parallelism=*/1, kNumLayers,
                  /*listener_port=*/0, /*num_shards=*/1, out)
                  .success());

  auto run_chunk = [&](int32_t start_layer, int count) {
    FfiBufferFixture start_layer_fixture(XLA_FFI_DataType_S32, &start_layer,
                                           {1});
    std::vector<FfiBufferFixture> fixtures;
    fixtures.reserve(count);
    std::vector<XLA_FFI_ArgType> types(count, XLA_FFI_ArgType_BUFFER);
    std::vector<void*> arg_ptrs(count);
    for (int i = 0; i < count; ++i) {
      fixtures.emplace_back(XLA_FFI_DataType_S32,
                            layer_data[(start_layer + i) % kNumLayers].data(),
                            std::vector<int64_t>{kSliceElements});
      arg_ptrs[i] = &fixtures.back().ffi_buf;
    }
    XLA_FFI_Args args;
    args.struct_size = sizeof(XLA_FFI_Args);
    args.extension_start = nullptr;
    args.size = count;
    args.types = types.data();
    args.args = arg_ptrs.data();
    xla::ffi::RemainingArgs remaining(&args, 0);
    std::vector<int32_t> status_data(1, 0);
    FfiBufferFixture status_fixture(XLA_FFI_DataType_S32, status_data.data(),
                                    {1});
    return TriggerMultiD2HImpl(shard_buf, start_layer_fixture.AsAnyBuffer(),
                               remaining, status_fixture.AsAnyBuffer());
  };

  ASSERT_TRUE(run_chunk(/*start_layer=*/0, kChunkSize).success());
  ASSERT_TRUE(run_chunk(/*start_layer=*/kChunkSize, kChunkSize).success());
  xla::ffi::Error oob_err = run_chunk(/*start_layer=*/kNumLayers - 1, 2);
  EXPECT_FALSE(oob_err.success());
  EXPECT_NE(oob_err.message().find("exceeds num_layers="), std::string::npos)
      << oob_err.message();

  // Verify pre-validation: a bad buffer at layer 1 must not overwrite layer 0.
  {
    int32_t start_layer = 0;
    FfiBufferFixture start_layer_fixture(XLA_FFI_DataType_S32, &start_layer,
                                           {1});
    std::vector<int32_t> modified_layer0(kSliceElements, 9999);
    std::vector<int32_t> undersized_layer1(1, 7777);
    FfiBufferFixture f0(XLA_FFI_DataType_S32, modified_layer0.data(),
                        {kSliceElements});
    FfiBufferFixture f1(XLA_FFI_DataType_S32, undersized_layer1.data(), {1});
    std::vector<XLA_FFI_ArgType> types(2, XLA_FFI_ArgType_BUFFER);
    std::vector<void*> arg_ptrs = {&f0.ffi_buf, &f1.ffi_buf};
    XLA_FFI_Args args{sizeof(XLA_FFI_Args), nullptr, 2, types.data(),
                      arg_ptrs.data()};
    xla::ffi::RemainingArgs remaining(&args, 0);
    std::vector<int32_t> status_data(1, 0);
    FfiBufferFixture status_fixture(XLA_FFI_DataType_S32, status_data.data(),
                                    {1});
    xla::ffi::Error bad_buf_err =
        TriggerMultiD2HImpl(shard_buf, start_layer_fixture.AsAnyBuffer(),
                            remaining, status_fixture.AsAnyBuffer());
    EXPECT_FALSE(bad_buf_err.success());
    EXPECT_NE(bad_buf_err.message().find("need at least"), std::string::npos)
        << bad_buf_err.message();
  }

  WeightSynchronizerBase* ws = StandardWs(kGlobalShard);
  ASSERT_NE(ws, nullptr);
  for (int l = 0; l < kNumLayers; ++l) {
    TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> host_buf,
                         std::as_const(*ws)
                             .GetHostBufferWithLocalIndex(l, /*local_slot=*/0)
                             .Await());
    ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
    const int32_t* host_data =
        reinterpret_cast<const int32_t*>(host_buf.data());
    for (int i = 0; i < kSliceElements; ++i) {
      EXPECT_EQ(host_data[i], layer_data[l][i])
          << "Mismatch at layer " << l << ", index " << i;
    }
  }
}

TEST_F(WeightSynchronizerFfiTest,
       TriggerMultiNumaSubmanagersDistinctAndNoCollision) {
  constexpr int kTotalShards = 8;
  constexpr int kShardsPerNuma = 4;
  constexpr int kNumLayers = 2;
  constexpr int kSliceElements = 256;
  constexpr int32_t kSliceByteSize = kSliceElements * sizeof(int32_t);
  constexpr int32_t kListenerPort = 0;  // Ephemeral port allocation

  std::vector<int32_t> slice_byte_sizes(kNumLayers, kSliceByteSize);
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, slice_byte_sizes.data(),
                                 {kNumLayers});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  // Create unique source data for each (shard, layer)
  std::vector<std::vector<std::vector<int32_t>>> shard_layer_data(
      kTotalShards, std::vector<std::vector<int32_t>>(
                        kNumLayers, std::vector<int32_t>(kSliceElements)));

  for (int s = 0; s < kTotalShards; ++s) {
    for (int l = 0; l < kNumLayers; ++l) {
      for (int i = 0; i < kSliceElements; ++i) {
        shard_layer_data[s][l][i] = s * 1000 + l * 100 + i;
      }
    }
  }

  // Execute InitAndD2h for all 8 shards with num_shards = 4
  for (int s = 0; s < kTotalShards; ++s) {
    int32_t global_shard = s;
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<FfiBufferFixture> anchor_fixtures;
    std::vector<xla::ffi::AnyBuffer> jax_arrays;
    anchor_fixtures.reserve(kNumLayers);
    jax_arrays.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      anchor_fixtures.emplace_back(XLA_FFI_DataType_S32,
                                   shard_layer_data[s][l].data(),
                                   std::vector<int64_t>{kSliceElements});
      jax_arrays.push_back(anchor_fixtures.back().AsAnyBuffer());
    }

    std::vector<int32_t> out_data(6, 0);
    FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
    xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

    xla::ffi::Error err = TriggerWeightSynchronizerInitAndD2hHelper(
        shard_buf, slice_byte_sizes_buf, jax_arrays,
        /*local_port=*/0, /*parallelism=*/1, kNumLayers, kListenerPort,
        kShardsPerNuma, out);
    ASSERT_TRUE(err.success()) << "InitAndD2h failed for shard " << global_shard
                               << ": " << err.message();
  }

  // Submanager 0 (shards 0..3)
  WeightSynchronizerBase* ws_0 = StandardWs(0);
  ASSERT_NE(ws_0, nullptr);
  for (int s = 1; s < 4; ++s) {
    EXPECT_EQ(StandardWs(s), ws_0)
        << "Shard " << s << " should share submanager 0";
  }

  // Submanager 1 (shards 4..7)
  WeightSynchronizerBase* ws_1 = StandardWs(4);
  ASSERT_NE(ws_1, nullptr);
  for (int s = 5; s < 8; ++s) {
    EXPECT_EQ(StandardWs(s), ws_1)
        << "Shard " << s << " should share submanager 1";
  }

  // Verify that ws_0 and ws_1 are distinct submanager instances
  EXPECT_NE(ws_0, ws_1)
      << "NUMA submanager 0 and submanager 1 must be distinct instances";

  // Verify global shard indices for each submanager
  for (int s = 0; s < kShardsPerNuma; ++s) {
    EXPECT_EQ(ws_0->global_shard_index(s), s);
    EXPECT_EQ(ws_1->global_shard_index(s), s + kShardsPerNuma);
  }

  // Verify host buffer data in ws_0 (shards 0..3)
  for (int s = 0; s < 4; ++s) {
    for (int l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> host_buf,
          std::as_const(*ws_0).GetHostBufferWithLocalIndex(l, s).Await());
      ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
      const int32_t* host_data =
          reinterpret_cast<const int32_t*>(host_buf.data());
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(host_data[i], shard_layer_data[s][l][i])
            << "Mismatch in ws_0 at shard " << s << ", layer " << l
            << ", index " << i;
      }
    }
  }

  // Verify host buffer data in ws_1 (shards 4..7)
  for (int s = 4; s < 8; ++s) {
    int slot = s - 4;
    for (int l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> host_buf,
          std::as_const(*ws_1).GetHostBufferWithLocalIndex(l, slot).Await());
      ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
      const int32_t* host_data =
          reinterpret_cast<const int32_t*>(host_buf.data());
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(host_data[i], shard_layer_data[s][l][i])
            << "Mismatch in ws_1 at shard " << s << " (slot " << slot
            << "), layer " << l << ", index " << i;
      }
    }
  }

  // Verify H2D roundtrip for all 8 shards
  for (int s = 0; s < kTotalShards; ++s) {
    int32_t global_shard = s;
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<std::vector<int32_t>> dst_data(
        kNumLayers, std::vector<int32_t>(kSliceElements, 0));
    std::vector<FfiBufferFixture> dst_fixtures;
    dst_fixtures.reserve(kNumLayers);
    std::vector<XLA_FFI_Buffer> ffi_bufs;
    ffi_bufs.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      dst_fixtures.emplace_back(XLA_FFI_DataType_S32, dst_data[l].data(),
                                std::vector<int64_t>{kSliceElements});
      ffi_bufs.push_back(dst_fixtures.back().ffi_buf);
    }

    std::vector<XLA_FFI_RetType> types(kNumLayers, XLA_FFI_RetType_BUFFER);
    std::vector<void*> rets_ptrs(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      rets_ptrs[l] = &ffi_bufs[l];
    }

    XLA_FFI_Rets rets;
    rets.struct_size = sizeof(XLA_FFI_Rets);
    rets.extension_start = nullptr;
    rets.size = kNumLayers;
    rets.types = types.data();
    rets.rets = rets_ptrs.data();

    xla::ffi::RemainingRets remaining_rets(&rets, 0);
    xla::ffi::Error err = TriggerMultiH2DImpl(shard_buf, remaining_rets);
    EXPECT_TRUE(err.success()) << "MultiH2D failed for shard " << global_shard
                               << ": " << err.message();

    for (int l = 0; l < kNumLayers; ++l) {
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(dst_data[l][i], shard_layer_data[s][l][i])
            << "H2D mismatch at shard " << global_shard << ", layer " << l
            << ", index " << i;
      }
    }
  }
}

TEST_F(WeightSynchronizerFfiTest, NonContiguousShardsInitAndD2hTest) {
  constexpr int kNumLayers = 3;
  constexpr int kSliceElements = 256;
  constexpr int kShardsPerHost = 4;
  constexpr int32_t kListenerPort = 61000;

  // 2 hosts with non-contiguous 2D subgrid shards:
  // Host 0: global shards [0, 1, 4, 5], local slots [0, 1, 2, 3]
  // Host 1: global shards [2, 3, 6, 7], local slots [0, 1, 2, 3]
  struct ShardAssignment {
    int32_t global_shard;
    int32_t local_slot;
    int32_t host_idx;
  };
  std::vector<ShardAssignment> assignments = {
      {0, 0, 0}, {1, 1, 0}, {4, 2, 0}, {5, 3, 0},
      {2, 0, 1}, {3, 1, 1}, {6, 2, 1}, {7, 3, 1},
  };

  std::vector<int32_t> slice_byte_sizes(kNumLayers,
                                        kSliceElements * sizeof(int32_t));
  FfiBufferFixture slice_sizes_fixture(XLA_FFI_DataType_S32,
                                       slice_byte_sizes.data(), {kNumLayers});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = slice_sizes_fixture.AsAnyBuffer();

  // Distinct test data per shard and per layer
  absl::flat_hash_map<int32_t, std::vector<std::vector<int32_t>>>
      shard_layer_data;
  for (const auto& a : assignments) {
    auto& layers = shard_layer_data[a.global_shard];
    layers.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      layers[l].resize(kSliceElements);
      for (int i = 0; i < kSliceElements; ++i) {
        layers[l][i] = (a.global_shard + 1) * 100000 + (l + 1) * 1000 + i;
      }
    }
  }

  for (const auto& a : assignments) {
    int32_t shard_info[3] = {a.global_shard, a.local_slot, a.host_idx};
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, shard_info, {3});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<FfiBufferFixture> anchor_fixtures;
    std::vector<xla::ffi::AnyBuffer> jax_arrays;
    anchor_fixtures.reserve(kNumLayers);
    jax_arrays.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      anchor_fixtures.emplace_back(XLA_FFI_DataType_S32,
                                   shard_layer_data[a.global_shard][l].data(),
                                   std::vector<int64_t>{kSliceElements});
      jax_arrays.push_back(anchor_fixtures.back().AsAnyBuffer());
    }

    std::vector<int32_t> out_data(6, 0);
    FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
    xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

    xla::ffi::Error err = TriggerWeightSynchronizerInitAndD2hHelper(
        shard_buf, slice_byte_sizes_buf, jax_arrays,
        /*local_port=*/0, /*parallelism=*/1, kNumLayers, kListenerPort,
        kShardsPerHost, out);
    ASSERT_TRUE(err.success()) << "InitAndD2h failed for shard "
                               << a.global_shard << ": " << err.message();
  }

  // Host 0: shards 0, 1, 4, 5
  WeightSynchronizerBase* ws_0 = StandardWs(0);
  ASSERT_NE(ws_0, nullptr);
  EXPECT_EQ(StandardWs(1), ws_0);
  EXPECT_EQ(StandardWs(4), ws_0);
  EXPECT_EQ(StandardWs(5), ws_0);

  // Host 1: shards 2, 3, 6, 7
  WeightSynchronizerBase* ws_1 = StandardWs(2);
  ASSERT_NE(ws_1, nullptr);
  EXPECT_EQ(StandardWs(3), ws_1);
  EXPECT_EQ(StandardWs(6), ws_1);
  EXPECT_EQ(StandardWs(7), ws_1);

  EXPECT_NE(ws_0, ws_1);

  // Verify global shard indices for host 0 and host 1
  EXPECT_EQ(ws_0->global_shard_index(0), 0);
  EXPECT_EQ(ws_0->global_shard_index(1), 1);
  EXPECT_EQ(ws_0->global_shard_index(2), 4);
  EXPECT_EQ(ws_0->global_shard_index(3), 5);

  EXPECT_EQ(ws_1->global_shard_index(0), 2);
  EXPECT_EQ(ws_1->global_shard_index(1), 3);
  EXPECT_EQ(ws_1->global_shard_index(2), 6);
  EXPECT_EQ(ws_1->global_shard_index(3), 7);

  // Verify host buffer data in ws_0 and ws_1
  for (const auto& a : assignments) {
    WeightSynchronizerBase* ws = (a.host_idx == 0) ? ws_0 : ws_1;
    for (int l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> host_buf,
                           std::as_const(*ws)
                               .GetHostBufferWithLocalIndex(l, a.local_slot)
                               .Await());
      ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
      const int32_t* host_data =
          reinterpret_cast<const int32_t*>(host_buf.data());
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(host_data[i], shard_layer_data[a.global_shard][l][i])
            << "Mismatch at shard " << a.global_shard << " (slot "
            << a.local_slot << "), layer " << l << ", index " << i;
      }
    }
  }

  // Verify H2D roundtrip for all shards
  for (const auto& a : assignments) {
    int32_t shard_info[3] = {a.global_shard, a.local_slot, a.host_idx};
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, shard_info, {3});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<std::vector<int32_t>> dst_data(
        kNumLayers, std::vector<int32_t>(kSliceElements, 0));
    std::vector<FfiBufferFixture> dst_fixtures;
    dst_fixtures.reserve(kNumLayers);
    std::vector<XLA_FFI_Buffer> ffi_bufs;
    ffi_bufs.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      dst_fixtures.emplace_back(XLA_FFI_DataType_S32, dst_data[l].data(),
                                std::vector<int64_t>{kSliceElements});
      ffi_bufs.push_back(dst_fixtures.back().ffi_buf);
    }

    std::vector<XLA_FFI_RetType> types(kNumLayers, XLA_FFI_RetType_BUFFER);
    std::vector<void*> rets_ptrs(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      rets_ptrs[l] = &ffi_bufs[l];
    }

    XLA_FFI_Rets rets;
    rets.struct_size = sizeof(XLA_FFI_Rets);
    rets.extension_start = nullptr;
    rets.size = kNumLayers;
    rets.types = types.data();
    rets.rets = rets_ptrs.data();

    xla::ffi::RemainingRets remaining_rets(&rets, 0);
    xla::ffi::Error err = TriggerMultiH2DImpl(shard_buf, remaining_rets);
    EXPECT_TRUE(err.success()) << "MultiH2D failed for shard " << a.global_shard
                               << ": " << err.message();

    for (int l = 0; l < kNumLayers; ++l) {
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(dst_data[l][i], shard_layer_data[a.global_shard][l][i])
            << "H2D mismatch at shard " << a.global_shard << ", layer " << l
            << ", index " << i;
      }
    }
  }
}

TEST_F(WeightSynchronizerFfiTest, TorusPermutedDeviceIdsInitAndD2hTest) {
  constexpr int kNumLayers = 2;
  constexpr int kSliceElements = 128;
  constexpr int kShardsPerHost = 4;
  constexpr int32_t kListenerPort = 61010;

  // Simulates a 2x2x2 torus slice where physical device IDs (d.id) are ordered
  // along a 4-chip ICI ring:
  // Host 0: physical d.id = [0, 1, 3, 2], slots = [0, 1, 2, 3], global = [0..3]
  // Host 1: physical d.id = [6, 7, 5, 4], slots = [0, 1, 2, 3], global = [4..7]
  struct ShardAssignment {
    int32_t device_id;
    int32_t local_slot;
    int32_t host_idx;
    int32_t global_mesh_idx;
  };
  std::vector<ShardAssignment> assignments = {
      {0, 0, 0, 0}, {1, 1, 0, 1}, {3, 2, 0, 2}, {2, 3, 0, 3},
      {6, 0, 1, 4}, {7, 1, 1, 5}, {5, 2, 1, 6}, {4, 3, 1, 7},
  };

  std::vector<int32_t> slice_byte_sizes(kNumLayers,
                                        kSliceElements * sizeof(int32_t));
  FfiBufferFixture slice_sizes_fixture(XLA_FFI_DataType_S32,
                                       slice_byte_sizes.data(), {kNumLayers});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = slice_sizes_fixture.AsAnyBuffer();

  absl::flat_hash_map<int32_t, std::vector<std::vector<int32_t>>>
      device_layer_data;
  for (const auto& a : assignments) {
    auto& layers = device_layer_data[a.device_id];
    layers.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      layers[l].resize(kSliceElements);
      for (int i = 0; i < kSliceElements; ++i) {
        layers[l][i] = (a.global_mesh_idx + 1) * 100000 + (l + 1) * 1000 + i;
      }
    }
  }

  for (const auto& a : assignments) {
    int32_t shard_info[4] = {a.device_id, a.local_slot, a.host_idx,
                             a.global_mesh_idx};
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, shard_info, {4});
    xla::ffi::AnyBuffer shard_buf = shard_fixture.AsAnyBuffer();

    std::vector<FfiBufferFixture> anchor_fixtures;
    std::vector<xla::ffi::AnyBuffer> jax_arrays;
    anchor_fixtures.reserve(kNumLayers);
    jax_arrays.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      anchor_fixtures.emplace_back(XLA_FFI_DataType_S32,
                                   device_layer_data[a.device_id][l].data(),
                                   std::vector<int64_t>{kSliceElements});
      jax_arrays.push_back(anchor_fixtures.back().AsAnyBuffer());
    }

    std::vector<int32_t> out_data(6, 0);
    FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
    xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

    xla::ffi::Error err = TriggerWeightSynchronizerInitAndD2hHelper(
        shard_buf, slice_byte_sizes_buf, jax_arrays,
        /*local_port=*/0, /*parallelism=*/1, kNumLayers, kListenerPort,
        kShardsPerHost, out);
    ASSERT_TRUE(err.success()) << "InitAndD2h failed for device " << a.device_id
                               << ": " << err.message();
  }

  WeightSynchronizerBase* ws_0 = StandardWs(0);
  WeightSynchronizerBase* ws_1 = StandardWs(6);
  ASSERT_NE(ws_0, nullptr);
  ASSERT_NE(ws_1, nullptr);
  EXPECT_NE(ws_0, ws_1);

  // Verify global shard indices match logical mesh order [0, 1, 2, 3] and
  // [4, 5, 6, 7], NOT physical device IDs [0, 1, 3, 2] or [6, 7, 5, 4].
  EXPECT_EQ(ws_0->global_shard_index(0), 0);
  EXPECT_EQ(ws_0->global_shard_index(1), 1);
  EXPECT_EQ(ws_0->global_shard_index(2), 2);
  EXPECT_EQ(ws_0->global_shard_index(3), 3);

  EXPECT_EQ(ws_1->global_shard_index(0), 4);
  EXPECT_EQ(ws_1->global_shard_index(1), 5);
  EXPECT_EQ(ws_1->global_shard_index(2), 6);
  EXPECT_EQ(ws_1->global_shard_index(3), 7);

  // Verify slot 2 holds device 3's data (tp=2) and slot 3 holds device 2's
  // data (tp=3).
  for (const auto& a : assignments) {
    WeightSynchronizerBase* ws = (a.host_idx == 0) ? ws_0 : ws_1;
    for (int l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(absl::Span<const uint8_t> host_buf,
                           std::as_const(*ws)
                               .GetHostBufferWithLocalIndex(l, a.local_slot)
                               .Await());
      ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
      const int32_t* host_data =
          reinterpret_cast<const int32_t*>(host_buf.data());
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(host_data[i], device_layer_data[a.device_id][l][i])
            << "Mismatch at device " << a.device_id << " (slot " << a.local_slot
            << "), layer " << l << ", index " << i;
      }
    }
  }
}

TEST_F(WeightSynchronizerFfiTest,
       InitAndD2hAndMultiH2DRecordsTelemetryMetrics) {
  auto& store = telemetry::RaidenMetricStore::GetGlobalMetricStore();
  ASSERT_TRUE(store.InitializeFromBackendNames({"cloud_logging"}).ok());
  store.GetAndResetMetricSamples();

  int32_t shard_idx_0 = 0;
  int32_t shard_idx_1 = 1;
  FfiBufferFixture shard_0_fixture(XLA_FFI_DataType_S32, &shard_idx_0, {1});
  FfiBufferFixture shard_1_fixture(XLA_FFI_DataType_S32, &shard_idx_1, {1});
  xla::ffi::AnyBuffer shard_0_buf = shard_0_fixture.AsAnyBuffer();
  xla::ffi::AnyBuffer shard_1_buf = shard_1_fixture.AsAnyBuffer();

  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});
  xla::ffi::AnyBuffer slice_byte_sizes_buf = sizes_fixture.AsAnyBuffer();

  std::vector<int32_t> src_data(256, 42);
  FfiBufferFixture src_fixture(XLA_FFI_DataType_S32, src_data.data(), {256});
  std::vector<xla::ffi::AnyBuffer> jax_arrays = {src_fixture.AsAnyBuffer()};

  std::vector<int32_t> out_data_0(6, 0);
  std::vector<int32_t> out_data_1(6, 0);
  FfiBufferFixture out_fixture_0(XLA_FFI_DataType_S32, out_data_0.data(), {6});
  FfiBufferFixture out_fixture_1(XLA_FFI_DataType_S32, out_data_1.data(), {6});
  xla::ffi::Result<xla::ffi::AnyBuffer> out_0 = out_fixture_0.AsAnyBuffer();
  xla::ffi::Result<xla::ffi::AnyBuffer> out_1 = out_fixture_1.AsAnyBuffer();

  xla::ffi::Error err0 = TriggerWeightSynchronizerInitAndD2hHelper(
      shard_0_buf, slice_byte_sizes_buf, jax_arrays,
      /*local_port=*/0, /*parallelism=*/1, /*num_layers=*/1,
      /*listener_port=*/10031, /*num_shards=*/2, out_0);
  ASSERT_TRUE(err0.success()) << err0.message();

  xla::ffi::Error err1 = TriggerWeightSynchronizerInitAndD2hHelper(
      shard_1_buf, slice_byte_sizes_buf, jax_arrays,
      /*local_port=*/0, /*parallelism=*/1, /*num_layers=*/1,
      /*listener_port=*/10031, /*num_shards=*/2, out_1);
  ASSERT_TRUE(err1.success()) << err1.message();

  auto d2h_samples = store.GetAndResetMetricSamples();
  ASSERT_EQ(d2h_samples.count("tpu_raiden_weight_sync_d2h_transfer_time_ms"),
            1u);
  EXPECT_EQ(d2h_samples["tpu_raiden_weight_sync_d2h_transfer_time_ms"].size(),
            2u);

  std::vector<int32_t> dst_data(256, 0);
  FfiBufferFixture dst_fixture(XLA_FFI_DataType_S32, dst_data.data(), {256});
  XLA_FFI_Buffer ffi_buf = dst_fixture.ffi_buf;
  XLA_FFI_RetType types[] = {XLA_FFI_RetType_BUFFER};
  void* rets_ptrs[] = {&ffi_buf};
  XLA_FFI_Rets rets;
  rets.struct_size = sizeof(XLA_FFI_Rets);
  rets.extension_start = nullptr;
  rets.size = 1;
  rets.types = types;
  rets.rets = rets_ptrs;
  xla::ffi::RemainingRets remaining_rets(&rets, 0);

  // Shard 0 (slot 0) finishes first: should record sample and NOT flush yet.
  testing::internal::CaptureStdout();
  err0 = TriggerMultiH2DImpl(shard_0_buf, remaining_rets);
  std::string stdout_after_shard0 = testing::internal::GetCapturedStdout();
  ASSERT_TRUE(err0.success()) << err0.message();
  EXPECT_EQ(stdout_after_shard0, "");

  // Shard 1 (slot 1) finishes last: should record second sample and flush both.
  testing::internal::CaptureStdout();
  err1 = TriggerMultiH2DImpl(shard_1_buf, remaining_rets);
  std::string stdout_after_shard1 = testing::internal::GetCapturedStdout();
  ASSERT_TRUE(err1.success()) << err1.message();
  EXPECT_NE(stdout_after_shard1.find("\"phase\":\"destination_h2d\""),
            std::string::npos);
  EXPECT_NE(stdout_after_shard1.find(
                "\"tpu_raiden_weight_sync_h2d_transfer_time_ms\":{\"count\":2"),
            std::string::npos);

  // Because the last finishing shard flushed to Cloud Logging, the buffer is
  // now drained.
  auto h2d_samples = store.GetAndResetMetricSamples();
  EXPECT_EQ(h2d_samples.count("tpu_raiden_weight_sync_h2d_transfer_time_ms"),
            0u);
  store.SetBackends({});
}

// What one delta init-and-D2H call returned.
struct DeltaCallResult {
  xla::ffi::Error error = xla::ffi::Error::Success();
  // The device's output row: endpoints, then the delta status columns.
  std::vector<int32_t> row;
};

// Arguments of a delta init-and-D2H call that the delta tests vary.
struct DeltaCallOptions {
  std::optional<uint64_t> base_generation;
  uint64_t new_generation = 0;
  int32_t num_shards = 1;
  // Number of layers the synchronizer is created with; the number of layers
  // passed if negative.
  int32_t num_layers = -1;
  size_t row_width = kDeltaRowWidth;
  // Optional slice_byte_sizes operand; derived from `layers` if empty.
  std::vector<int32_t> raw_sizes;
  // The generations operand; built from the generations above if empty.
  std::vector<int32_t> raw_generations;
  // Optional per-layer XLA FFI dtypes (defaults to U8 for every layer).
  std::vector<XLA_FFI_DataType> layer_dtypes;
  XLA_FFI_DataType capacities_dtype = XLA_FFI_DataType_S32;
  XLA_FFI_DataType generations_dtype = XLA_FFI_DataType_S32;
  XLA_FFI_DataType out_dtype = XLA_FFI_DataType_S32;
  bool null_first_layer_data = false;
};

// Runs the delta init-and-D2H handler for |shard_idx| with |layers| as the
// device contents of every weight layer.
DeltaCallResult DeltaCall(int32_t shard_idx,
                          std::vector<std::vector<uint8_t>>& layers,
                          std::vector<int32_t> capacities,
                          const DeltaCallOptions& options) {
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  std::vector<int32_t> sizes = options.raw_sizes;
  const bool derive_sizes = sizes.empty();
  std::vector<FfiBufferFixture> anchor_fixtures;
  anchor_fixtures.reserve(layers.size());
  std::vector<xla::ffi::AnyBuffer> anchors;
  for (size_t i = 0; i < layers.size(); ++i) {
    std::vector<uint8_t>& layer = layers[i];
    if (derive_sizes) {
      sizes.push_back(static_cast<int32_t>(layer.size()));
    }
    const XLA_FFI_DataType dtype = i < options.layer_dtypes.size()
                                       ? options.layer_dtypes[i]
                                       : XLA_FFI_DataType_U8;
    int64_t elem_count = static_cast<int64_t>(layer.size());
    if (dtype == XLA_FFI_DataType_BF16) {
      elem_count = static_cast<int64_t>(layer.size()) / 2;
    } else if (dtype == XLA_FFI_DataType_F32) {
      elem_count = static_cast<int64_t>(layer.size()) / 4;
    } else if (dtype == XLA_FFI_DataType_S4 ||
               dtype == XLA_FFI_DataType_F4E2M1FN) {
      elem_count = static_cast<int64_t>(layer.size()) * 2;
    }
    void* data = (i == 0 && options.null_first_layer_data)
                     ? nullptr
                     : static_cast<void*>(layer.data());
    anchor_fixtures.emplace_back(dtype, data, std::vector<int64_t>{elem_count});
    anchors.push_back(anchor_fixtures.back().AsAnyBuffer());
  }
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, sizes.data(),
                                 {static_cast<int64_t>(sizes.size())});
  int32_t empty_cap_sentinel = 0;
  FfiBufferFixture capacities_fixture(
      options.capacities_dtype,
      capacities.empty() ? &empty_cap_sentinel : capacities.data(),
      {static_cast<int64_t>(capacities.size())});
  std::vector<int32_t> generations = options.raw_generations;
  if (generations.empty()) {
    const uint64_t base = options.base_generation.value_or(0);
    generations = {
        options.base_generation.has_value() ? 1 : 0,
        static_cast<int32_t>(static_cast<uint32_t>(base)),
        static_cast<int32_t>(static_cast<uint32_t>(base >> 32)),
        static_cast<int32_t>(static_cast<uint32_t>(options.new_generation)),
        static_cast<int32_t>(
            static_cast<uint32_t>(options.new_generation >> 32))};
  }
  FfiBufferFixture generations_fixture(
      options.generations_dtype, generations.data(),
      {static_cast<int64_t>(generations.size())});
  DeltaCallResult result;
  // Poisoned, so that a column the handler leaves unwritten is noticed.
  result.row.assign(options.row_width, -7);
  FfiBufferFixture out_fixture(options.out_dtype, result.row.data(),
                               {static_cast<int64_t>(result.row.size())});
  result.error = TriggerWeightSynchronizerInitAndD2hDeltaHelper(
      shard_fixture.AsAnyBuffer(), sizes_fixture.AsAnyBuffer(),
      capacities_fixture.AsAnyBuffer(), generations_fixture.AsAnyBuffer(),
      anchors, /*local_port=*/0, /*parallelism=*/1,
      options.num_layers >= 0 ? options.num_layers
                              : static_cast<int32_t>(layers.size()),
      /*listener_port=*/0, options.num_shards, out_fixture.AsAnyBuffer());
  return result;
}

struct ScopedEnvVar {
  const char* name;
  std::optional<std::string> prev;
  ScopedEnvVar(const char* env_name, const char* value) : name(env_name) {
    if (const char* cur = std::getenv(name); cur != nullptr) {
      prev = cur;
    }
    setenv(name, value, /*overwrite=*/1);
  }
  ~ScopedEnvVar() {
    if (prev.has_value()) {
      setenv(name, prev->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name);
    }
  }
};

// Returns a copy of the first |size| bytes of the staging buffer of
// (|layer|, |slot|) in |shard_idx|'s synchronizer.
std::vector<uint8_t> Staging(int32_t shard_idx, size_t layer, size_t size,
                             size_t slot = 0) {
  absl::StatusOr<absl::Span<uint8_t>> buffer =
      StandardWs(shard_idx)->GetHostBufferWithLocalIndex(layer, slot).Await();
  CHECK_OK(buffer.status());
  CHECK_GE(buffer->size(), size);
  return std::vector<uint8_t>(buffer->begin(), buffer->begin() + size);
}

// Returns the delta segment in the patch layer |patch_layer| of |slot|, for a
// weight shard of |shard_elements| elements of |element_size| bytes and
// |capacity| entries.
std::vector<uint32_t> Segment(int32_t shard_idx, size_t patch_layer,
                              size_t shard_elements, uint32_t capacity,
                              size_t slot = 0, uint32_t element_size = 1) {
  absl::StatusOr<delta::SegmentLayout> layout =
      delta::SegmentLayout::Create(shard_elements, element_size, capacity);
  CHECK_OK(layout.status());
  const std::vector<uint8_t> bytes =
      Staging(shard_idx, patch_layer, layout->total_words() * 4, slot);
  std::vector<uint32_t> words(layout->total_words());
  std::memcpy(words.data(), bytes.data(), bytes.size());
  return words;
}

// Returns `size` bytes that differ from one `seed` to the next in every byte.
std::vector<uint8_t> PatternBytes(size_t size, uint8_t seed) {
  std::vector<uint8_t> bytes(size);
  for (size_t i = 0; i < size; ++i) {
    bytes[i] = static_cast<uint8_t>(i * 31 + seed);
  }
  return bytes;
}

uint64_t ChangedElementsOf(const std::vector<int32_t>& row) {
  return uint64_t{static_cast<uint32_t>(row[kDeltaRowChangedLow])} |
         uint64_t{static_cast<uint32_t>(row[kDeltaRowChangedHigh])} << 32;
}

constexpr int32_t kStatusOk = static_cast<int32_t>(delta::SegmentStatus::kOk);
constexpr int32_t kStatusOverflow =
    static_cast<int32_t>(delta::SegmentStatus::kOverflow);
constexpr int32_t kStatusNoBase =
    static_cast<int32_t>(delta::SegmentStatus::kNoBase);

TEST_F(WeightSynchronizerFfiTest, DeltaFirstCallHasNoBaseAndStagesWeights) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(1000, 1)};

  // The caller names a base, but the staging buffer has never been filled.
  DeltaCallResult result =
      DeltaCall(0, layers, {64}, {.base_generation = 4, .new_generation = 5});

  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(ChangedElementsOf(result.row), 0);
  EXPECT_EQ(result.row[kDeltaRowMaxSegmentChanged], 0);
  EXPECT_EQ(result.row[kDeltaRowSegments], 1);
  EXPECT_EQ(result.row[kDeltaRowSegments + 1], 0);
  EXPECT_GT(result.row[4], 0) << "data port column";
  EXPECT_EQ(Staging(0, 0, 1000), layers[0]);
  TF_ASSERT_OK_AND_ASSIGN(const delta::SegmentLayout layout,
                       delta::SegmentLayout::Create(1000, 1, 64));
  const std::vector<uint32_t> segment = Segment(0, 1, 1000, 64);
  TF_ASSERT_OK_AND_ASSIGN(const delta::ValidatedSegment validated,
                       delta::ValidateSegment(layout, segment));
  EXPECT_EQ(validated.status(), delta::SegmentStatus::kNoBase);
  EXPECT_EQ(validated.new_generation(), 5);
}

TEST_F(WeightSynchronizerFfiTest, DeltaSecondCallWritesTheByteDiff) {
  const std::vector<uint8_t> old_bytes = PatternBytes(5000, 1);
  std::vector<uint8_t> new_bytes = old_bytes;
  for (const size_t index : {size_t{0}, size_t{7}, size_t{63}, size_t{64},
                             size_t{2500}, size_t{4999}}) {
    new_bytes[index] ^= 0x80;
  }
  std::vector<std::vector<uint8_t>> layers = {old_bytes};
  ASSERT_TRUE(
      DeltaCall(0, layers, {64}, {.new_generation = 10}).error.success());
  layers[0] = new_bytes;

  // Generations above 2^32 check that both halves travel.
  const uint64_t new_generation = (uint64_t{3} << 32) + 11;
  DeltaCallResult result =
      DeltaCall(0, layers, {64},
                {.base_generation = 10, .new_generation = new_generation});

  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(result.row), 6);
  EXPECT_EQ(result.row[kDeltaRowMaxSegmentChanged], 6);
  EXPECT_EQ(result.row[kDeltaRowSegments], 1);
  EXPECT_EQ(Staging(0, 0, 5000), new_bytes);
  // Applying the segment to the old bytes must give the new bytes.
  TF_ASSERT_OK_AND_ASSIGN(const delta::SegmentLayout layout,
                       delta::SegmentLayout::Create(5000, 1, 64));
  const std::vector<uint32_t> segment = Segment(0, 1, 5000, 64);
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::ValidatedSegment validated,
      delta::ValidateSegment(
          layout, segment,
          {.base_generation = 10, .new_generation = new_generation}));
  ASSERT_EQ(validated.status(), delta::SegmentStatus::kOk);
  EXPECT_EQ(validated.entry_count(), 6);
  std::vector<uint8_t> patched = old_bytes;
  ABSL_ASSERT_OK(delta::ApplySegment(validated, absl::MakeSpan(patched),
                                     delta::MapIdentity));
  EXPECT_EQ(patched, new_bytes);
}

TEST_F(WeightSynchronizerFfiTest, DeltaWithoutChangesGivesEmptyOkSegment) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(300, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {8}, {.new_generation = 1}).error.success());

  DeltaCallResult result =
      DeltaCall(0, layers, {8}, {.base_generation = 1, .new_generation = 2});

  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(result.row), 0);
}

TEST_F(WeightSynchronizerFfiTest, DeltaBaseThatIsNotTheStagedOneGivesNoBase) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(300, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {8}, {.new_generation = 1}).error.success());
  layers[0][5] ^= 1;

  // Staging holds generation 1; the receivers are said to hold 9.
  DeltaCallResult wrong_base =
      DeltaCall(0, layers, {8}, {.base_generation = 9, .new_generation = 2});
  ASSERT_TRUE(wrong_base.error.success()) << wrong_base.error.message();
  EXPECT_EQ(wrong_base.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(Staging(0, 0, 300), layers[0]);

  // No base named at all.
  layers[0][6] ^= 1;
  DeltaCallResult no_base = DeltaCall(0, layers, {8}, {.new_generation = 3});
  ASSERT_TRUE(no_base.error.success()) << no_base.error.message();
  EXPECT_EQ(no_base.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(Staging(0, 0, 300), layers[0]);

  // A NO_BASE round still leaves a base for the next one.
  layers[0][7] ^= 1;
  DeltaCallResult ok =
      DeltaCall(0, layers, {8}, {.base_generation = 3, .new_generation = 4});
  ASSERT_TRUE(ok.error.success()) << ok.error.message();
  EXPECT_EQ(ok.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(ok.row), 1);
}

TEST_F(WeightSynchronizerFfiTest,
       DeltaDenseBf16StatsProbeLogsExactCountsAcrossShards) {
  ScopedEnvVar env("RAIDEN_LOG_DENSE_BF16_STATS", "1");

  // Layers 0 (8 bf16) and 2 (4 bf16) are non-delta BF16; layer 1 is delta U8;
  // layer 3 is non-delta U8 (must be excluded from BF16 stats).
  const std::vector<int32_t> capacities = {0, 16, 0, 0};
  const std::vector<XLA_FFI_DataType> dtypes = {
      XLA_FFI_DataType_BF16, XLA_FFI_DataType_U8, XLA_FFI_DataType_BF16,
      XLA_FFI_DataType_U8};
  std::vector<std::vector<uint8_t>> shard0 = {
      PatternBytes(16, 1), PatternBytes(32, 2), PatternBytes(8, 3),
      PatternBytes(12, 4)};
  std::vector<std::vector<uint8_t>> shard1 = {
      PatternBytes(16, 5), PatternBytes(32, 6), PatternBytes(8, 7),
      PatternBytes(12, 8)};

  // R0 (no prior dense staging): must NOT emit DENSE_BF16_STATS.
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, ::testing::_,
                         ::testing::HasSubstr("DENSE_BF16_STATS")))
        .Times(0);
    log.StartCapturingLogs();
    const DeltaCallOptions r0 = {
        .new_generation = 1, .num_shards = 2, .layer_dtypes = dtypes};
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r0).error.success());
    ASSERT_TRUE(DeltaCall(1, shard1, capacities, r0).error.success());
  }

  // R1 (delta round):
  // - layer 0 (8 bf16/shard): shard0 changes 1 elem, shard1 changes 5 elems
  //   (including flipping both bytes of one 16-bit element -> counts as 1).
  // - layer 2 (4 bf16/shard): shard0 changes 3 elems, shard1 changes 0 elems.
  // - layer 3 (non-delta U8): mutated on both shards, ignored by BF16 probe.
  shard0[0][0] ^= 0x01;  // elem 0 low byte
  shard0[2][0] ^= 0x01;  // elem 0
  shard0[2][3] ^= 0x80;  // elem 1 high byte
  shard0[2][6] ^= 0x04;  // elem 3
  shard0[3][0] ^= 0xff;
  shard1[0][0] ^= 0x01;   // elem 0 low byte
  shard1[0][1] ^= 0x02;   // elem 0 high byte (same bf16 element!)
  shard1[0][2] ^= 0x01;   // elem 1
  shard1[0][5] ^= 0x01;   // elem 2
  shard1[0][8] ^= 0x01;   // elem 4
  shard1[0][15] ^= 0x01;  // elem 7
  shard1[3][1] ^= 0xff;
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, ::testing::_,
                         ::testing::StrEq(
                             "DENSE_BF16_STATS gen=2 base=1 host_shards=2 "
                             "first_shard=0 total=24 changed=9 frac=0.375000 "
                             "layers=0:6:5:8,2:3:3:4")))
        .Times(1);
    log.StartCapturingLogs();
    const DeltaCallOptions r1 = {.base_generation = 1,
                                 .new_generation = 2,
                                 .num_shards = 2,
                                 .layer_dtypes = dtypes};
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r1).error.success());
    ASSERT_TRUE(DeltaCall(1, shard1, capacities, r1).error.success());
  }
  // Fused compare-and-copy must leave staging identical to the new weights.
  for (size_t layer = 0; layer < shard0.size(); ++layer) {
    EXPECT_EQ(Staging(0, layer, shard0[layer].size(), /*slot=*/0),
              shard0[layer]);
    EXPECT_EQ(Staging(1, layer, shard1[layer].size(), /*slot=*/1),
              shard1[layer]);
  }

  // R2 (FULL round with base_generation=nullopt): still logs dense BF16 diff
  // against R1's staged dense weights.
  shard0[0][4] ^= 0x01;   // elem 2
  shard0[0][10] ^= 0x01;  // elem 5
  shard1[2][2] ^= 0x01;   // elem 1
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, ::testing::_,
                         ::testing::StrEq(
                             "DENSE_BF16_STATS gen=3 base=2 host_shards=2 "
                             "first_shard=0 total=24 changed=3 frac=0.125000 "
                             "layers=0:2:2:8,2:1:1:4")))
        .Times(1);
    log.StartCapturingLogs();
    const DeltaCallOptions r2 = {
        .new_generation = 3, .num_shards = 2, .layer_dtypes = dtypes};
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r2).error.success());
    ASSERT_TRUE(DeltaCall(1, shard1, capacities, r2).error.success());
  }

  // Plain single-layer D2H on a non-delta layer invalidates shard 0's dense
  // base, so R3 must not emit a stale host-wide diff and must reclaim gen=4.
  std::vector<uint8_t> other = PatternBytes(16, 99);
  int32_t shard0_idx = 0;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &shard0_idx, {1});
  FfiBufferFixture other_fixture(XLA_FFI_DataType_BF16, other.data(), {8});
  ASSERT_TRUE(TriggerD2HImpl(other_fixture.AsAnyBuffer(),
                             shard_fixture.AsAnyBuffer(), /*layer_idx=*/0,
                             other_fixture.AsAnyBuffer())
                  .success());
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, ::testing::_,
                         ::testing::HasSubstr("DENSE_BF16_STATS")))
        .Times(0);
    log.StartCapturingLogs();
    const DeltaCallOptions r3 = {.base_generation = 3,
                                 .new_generation = 4,
                                 .num_shards = 2,
                                 .layer_dtypes = dtypes};
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r3).error.success());
    ASSERT_TRUE(DeltaCall(1, shard1, capacities, r3).error.success());
  }
  FfiDeltaState* delta_state =
      WeightSynchronizerFfiManager::Default().GetDeltaState(0);
  ASSERT_NE(delta_state, nullptr);
  {
    absl::MutexLock lock(delta_state->dense_stats_mu);
    EXPECT_TRUE(delta_state->dense_stats_by_gen.empty());
  }
}

TEST_F(WeightSynchronizerFfiTest,
       DeltaDenseBf16StatsSuppressesMismatchedBaseAndDuplicateSlot) {
  ScopedEnvVar env("RAIDEN_LOG_DENSE_BF16_STATS", "1");
  const std::vector<int32_t> capacities = {0, 8};
  const std::vector<XLA_FFI_DataType> dtypes = {XLA_FFI_DataType_BF16,
                                                XLA_FFI_DataType_U8};
  std::vector<std::vector<uint8_t>> shard0 = {PatternBytes(8, 1),
                                              PatternBytes(16, 2)};
  std::vector<std::vector<uint8_t>> shard1 = {PatternBytes(8, 3),
                                              PatternBytes(16, 4)};
  const DeltaCallOptions r0 = {
      .new_generation = 1, .num_shards = 2, .layer_dtypes = dtypes};
  ASSERT_TRUE(DeltaCall(0, shard0, capacities, r0).error.success());
  ASSERT_TRUE(DeltaCall(1, shard1, capacities, r0).error.success());

  // Duplicate call on shard 0 for gen=2 must not flush before shard 1 reports.
  shard0[0][0] ^= 0x01;
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, ::testing::_,
                         ::testing::HasSubstr("DENSE_BF16_STATS")))
        .Times(0);
    log.StartCapturingLogs();
    const DeltaCallOptions r1 = {
        .base_generation = 1,
        .new_generation = 2,
        .num_shards = 2,
        .layer_dtypes = dtypes,
    };
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r1).error.success());
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r1).error.success());
  }

  // Shard 0 is now at gen=2 while shard 1 is still at gen=1; gen=3 must not
  // mix diffs from different base generations.
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, ::testing::_,
                         ::testing::HasSubstr("DENSE_BF16_STATS")))
        .Times(0);
    log.StartCapturingLogs();
    const DeltaCallOptions r2 = {
        .new_generation = 3, .num_shards = 2, .layer_dtypes = dtypes};
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, r2).error.success());
    ASSERT_TRUE(DeltaCall(1, shard1, capacities, r2).error.success());
  }
}

TEST_F(WeightSynchronizerFfiTest,
       DeltaDenseBf16StatsEvictsOldestInsertedForNonMonotonicGenerations) {
  ScopedEnvVar env("RAIDEN_LOG_DENSE_BF16_STATS", "1");
  const std::vector<int32_t> capacities = {0, 8};
  const std::vector<XLA_FFI_DataType> dtypes = {XLA_FFI_DataType_BF16,
                                                XLA_FFI_DataType_U8};
  std::vector<std::vector<uint8_t>> shard0 = {PatternBytes(8, 1),
                                              PatternBytes(16, 2)};
  std::vector<std::vector<uint8_t>> shard1 = {PatternBytes(8, 3),
                                              PatternBytes(16, 4)};
  const DeltaCallOptions baseline = {
      .new_generation = 1, .num_shards = 2, .layer_dtypes = dtypes};
  ASSERT_TRUE(DeltaCall(0, shard0, capacities, baseline).error.success());
  ASSERT_TRUE(DeltaCall(1, shard1, capacities, baseline).error.success());

  // Only shard 0 reports 17 descending generations (100..84), exceeding the
  // pending cap (16). FIFO eviction drops 100 (oldest inserted) and keeps 85;
  // min-key eviction would have dropped 85 and kept 100.
  for (uint64_t gen = 100; gen >= 84; --gen) {
    const DeltaCallOptions opts = {
        .new_generation = gen, .num_shards = 2, .layer_dtypes = dtypes};
    ASSERT_TRUE(DeltaCall(0, shard0, capacities, opts).error.success());
  }
  FfiDeltaState* delta_state =
      WeightSynchronizerFfiManager::Default().GetDeltaState(0);
  ASSERT_NE(delta_state, nullptr);
  {
    absl::MutexLock lock(delta_state->dense_stats_mu);
    EXPECT_EQ(delta_state->dense_stats_by_gen.size(), 16u);
    EXPECT_FALSE(delta_state->dense_stats_by_gen.contains(100));
    EXPECT_TRUE(delta_state->dense_stats_by_gen.contains(99));
    EXPECT_TRUE(delta_state->dense_stats_by_gen.contains(85));
    EXPECT_TRUE(delta_state->dense_stats_by_gen.contains(84));
  }
}

TEST_F(WeightSynchronizerFfiTest,
       DeltaBf16TwoByteElementsEncodeValidateMultiPageAndReuseChecks) {
  // Layer 0: multi-page BF16 delta (65,536 + 100 elems = 2 pages = 131,272 B).
  // Layer 1: 1-byte U8 delta (256 elems = 1 page).
  // Layer 2: non-delta F32 (64 bytes, allowed because capacity == 0).
  constexpr size_t kBf16Elems = 65536 + 100;
  constexpr uint32_t kBf16Cap = 16;
  constexpr uint32_t kU8Cap = 8;
  const std::vector<int32_t> capacities = {kBf16Cap, kU8Cap, 0};
  const std::vector<XLA_FFI_DataType> dtypes = {
      XLA_FFI_DataType_BF16, XLA_FFI_DataType_U8, XLA_FFI_DataType_F32};

  std::vector<std::vector<uint8_t>> layers = {PatternBytes(kBf16Elems * 2, 1),
                                              PatternBytes(256, 2),
                                              PatternBytes(64, 3)};
  const std::vector<uint8_t> old_bf16 = layers[0];

  // R0: NO_BASE stages all layers.
  DeltaCallResult r0 = DeltaCall(0, layers, capacities,
                                 {.new_generation = 1, .layer_dtypes = dtypes});
  ASSERT_TRUE(r0.error.success()) << r0.error.message();
  EXPECT_EQ(r0.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(r0.row[kDeltaRowSegments], 2);
  EXPECT_EQ(StandardWs(0)->num_layers(), 5);  // 3 weight + 2 patch layers.

  // R1: mutate 3 BF16 elements spanning page 0 and page 1 + 1 U8 byte.
  layers[0][0] ^= 0x01;              // page 0, elem 0 (low byte)
  layers[0][65535 * 2 + 1] ^= 0x80;  // page 0, elem 65535 (high byte)
  layers[0][65536 * 2] ^= 0x55;      // page 1, elem 0 (both bytes)
  layers[0][65536 * 2 + 1] ^= 0xAA;
  layers[1][42] ^= 0x07;
  DeltaCallResult r1 = DeltaCall(
      0, layers, capacities,
      {.base_generation = 1, .new_generation = 2, .layer_dtypes = dtypes});
  ASSERT_TRUE(r1.error.success()) << r1.error.message();
  EXPECT_EQ(r1.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(r1.row), 4);
  EXPECT_EQ(r1.row[kDeltaRowMaxSegmentChanged], 3);
  EXPECT_EQ(Staging(0, 0, kBf16Elems * 2), layers[0]);

  // Validate and apply the 2-page BF16 segment from patch layer 3.
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::SegmentLayout bf16_layout,
      delta::SegmentLayout::Create(kBf16Elems, /*element_size=*/2, kBf16Cap));
  ASSERT_EQ(bf16_layout.num_pages(), 2);
  const std::vector<uint32_t> seg_words =
      Segment(0, /*patch_layer=*/3, kBf16Elems, kBf16Cap, /*slot=*/0,
              /*element_size=*/2);
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::ValidatedSegment validated,
      delta::ValidateSegment(bf16_layout, seg_words,
                             {.base_generation = 1, .new_generation = 2}));
  EXPECT_EQ(validated.status(), delta::SegmentStatus::kOk);
  EXPECT_EQ(validated.entry_count(), 3);
  std::vector<uint8_t> patched = old_bf16;
  ABSL_ASSERT_OK(delta::ApplySegment(
      validated, absl::MakeSpan(patched),
      [](absl::Span<const uint64_t> src, absl::Span<uint64_t> pos) {
        for (size_t i = 0; i < src.size(); ++i) pos[i] = src[i] * 2;
      }));
  EXPECT_EQ(patched, layers[0]);

  // R2: zero changes produces valid 0-entry kOk segment.
  DeltaCallResult r2 = DeltaCall(
      0, layers, capacities,
      {.base_generation = 2, .new_generation = 3, .layer_dtypes = dtypes});
  ASSERT_TRUE(r2.error.success()) << r2.error.message();
  EXPECT_EQ(r2.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(r2.row), 0);

  // Reuse with a different element size on layer 0 (U8 instead of BF16) fails.
  const std::vector<XLA_FFI_DataType> mismatched_dtypes = {
      XLA_FFI_DataType_U8, XLA_FFI_DataType_U8, XLA_FFI_DataType_F32};
  DeltaCallResult bad_reuse = DeltaCall(0, layers, capacities,
                                        {.base_generation = 3,
                                         .new_generation = 4,
                                         .layer_dtypes = mismatched_dtypes});
  EXPECT_EQ(bad_reuse.error.errc(), xla::ffi::ErrorCode::kFailedPrecondition);
  EXPECT_THAT(bad_reuse.error.message(),
              ::testing::HasSubstr("patch element sizes"));

  // Fresh instance rejects delta-encoding 4-byte F32 and sub-byte dtypes.
  WeightSynchronizerFfiManager::Default().Clear(/*delete_instances=*/true);
  ClearSharedWsMap();
  std::vector<std::vector<uint8_t>> unsupported = {PatternBytes(64, 9)};
  for (const XLA_FFI_DataType bad_dtype :
       {XLA_FFI_DataType_F32, XLA_FFI_DataType_S4, XLA_FFI_DataType_F4E2M1FN}) {
    DeltaCallResult bad =
        DeltaCall(0, unsupported, {8},
                  {.new_generation = 1, .layer_dtypes = {bad_dtype}});
    EXPECT_EQ(bad.error.errc(), xla::ffi::ErrorCode::kInvalidArgument)
        << "dtype=" << static_cast<int>(bad_dtype);
    EXPECT_THAT(bad.error.message(),
                ::testing::HasSubstr("element size must be 1 or 2"));
  }
}

TEST_F(WeightSynchronizerFfiTest, DeltaOverflowStagesWeightsAndKeepsCounting) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(300, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {4}, {.new_generation = 1}).error.success());
  for (size_t i = 0; i < 5; ++i) layers[0][i * 50] ^= 1;

  DeltaCallResult overflow =
      DeltaCall(0, layers, {4}, {.base_generation = 1, .new_generation = 2});

  ASSERT_TRUE(overflow.error.success()) << overflow.error.message();
  EXPECT_EQ(overflow.row[kDeltaRowStatus], kStatusOverflow);
  EXPECT_EQ(ChangedElementsOf(overflow.row), 5);
  EXPECT_EQ(overflow.row[kDeltaRowMaxSegmentChanged], 5);
  EXPECT_EQ(Staging(0, 0, 300), layers[0]);
  TF_ASSERT_OK_AND_ASSIGN(const delta::SegmentLayout layout,
                       delta::SegmentLayout::Create(300, 1, 4));
  const std::vector<uint32_t> overflow_seg = Segment(0, 1, 300, 4);
  TF_ASSERT_OK_AND_ASSIGN(const delta::ValidatedSegment validated,
                       delta::ValidateSegment(layout, overflow_seg));
  EXPECT_EQ(validated.status(), delta::SegmentStatus::kOverflow);

  // The overflowed round was staged in full, so it is a base for the next.
  layers[0][1] ^= 1;
  DeltaCallResult ok =
      DeltaCall(0, layers, {4}, {.base_generation = 2, .new_generation = 3});
  ASSERT_TRUE(ok.error.success()) << ok.error.message();
  EXPECT_EQ(ok.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(ok.row), 1);
}

TEST_F(WeightSynchronizerFfiTest, DeltaPatchLayersFollowTheWeightLayers) {
  // Layers 1 and 3 are delta-encoded; 0 and 2 are not.
  std::vector<std::vector<uint8_t>> layers = {
      PatternBytes(100, 1), PatternBytes(200, 2), PatternBytes(300, 3),
      PatternBytes(400, 4)};
  const std::vector<int32_t> capacities = {0, 16, 0, 32};
  ASSERT_TRUE(
      DeltaCall(0, layers, capacities, {.new_generation = 1}).error.success());
  const std::vector<std::vector<uint8_t>> old_layers = layers;
  layers[0][3] ^= 1;
  layers[1][4] ^= 1;
  layers[2][5] ^= 1;
  layers[3][6] ^= 1;
  layers[3][7] ^= 1;

  DeltaCallResult result = DeltaCall(
      0, layers, capacities, {.base_generation = 1, .new_generation = 2});

  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(result.row), 3);
  EXPECT_EQ(result.row[kDeltaRowMaxSegmentChanged], 2);
  EXPECT_EQ(result.row[kDeltaRowSegments], 2);
  // Four weight layers at their own indices, then two patch layers.
  EXPECT_EQ(StandardWs(0)->num_layers(), 6);
  for (size_t layer = 0; layer < layers.size(); ++layer) {
    EXPECT_EQ(Staging(0, layer, layers[layer].size()), layers[layer])
        << "layer " << layer;
  }
  struct Expected {
    size_t weight_layer;
    size_t patch_layer;
    uint32_t capacity;
    uint32_t entries;
  };
  for (const Expected& expected :
       {Expected{1, 4, 16, 1}, Expected{3, 5, 32, 2}}) {
    const size_t size = layers[expected.weight_layer].size();
    TF_ASSERT_OK_AND_ASSIGN(
        const delta::SegmentLayout layout,
        delta::SegmentLayout::Create(size, 1, expected.capacity));
    const std::vector<uint32_t> segment =
        Segment(0, expected.patch_layer, size, expected.capacity);
    TF_ASSERT_OK_AND_ASSIGN(const delta::ValidatedSegment validated,
                         delta::ValidateSegment(layout, segment));
    EXPECT_EQ(validated.entry_count(), expected.entries);
    std::vector<uint8_t> patched = old_layers[expected.weight_layer];
    ABSL_ASSERT_OK(delta::ApplySegment(validated, absl::MakeSpan(patched),
                                       delta::MapIdentity));
    EXPECT_EQ(patched, layers[expected.weight_layer]);
  }
}

TEST_F(WeightSynchronizerFfiTest, DeltaShardsOfOneInstanceKeepSeparateState) {
  std::vector<std::vector<uint8_t>> shard0 = {PatternBytes(256, 1)};
  std::vector<std::vector<uint8_t>> shard1 = {PatternBytes(256, 2)};
  const DeltaCallOptions first = {.new_generation = 1, .num_shards = 2};
  ASSERT_TRUE(DeltaCall(0, shard0, {8}, first).error.success());
  ASSERT_TRUE(DeltaCall(1, shard1, {8}, first).error.success());
  ASSERT_EQ(StandardWs(0), StandardWs(1));
  shard0[0][10] ^= 1;
  shard1[0][20] ^= 1;
  shard1[0][21] ^= 1;

  const DeltaCallOptions second = {
      .base_generation = 1, .new_generation = 2, .num_shards = 2};
  DeltaCallResult result0 = DeltaCall(0, shard0, {8}, second);
  DeltaCallResult result1 = DeltaCall(1, shard1, {8}, second);

  ASSERT_TRUE(result0.error.success()) << result0.error.message();
  ASSERT_TRUE(result1.error.success()) << result1.error.message();
  EXPECT_EQ(ChangedElementsOf(result0.row), 1);
  EXPECT_EQ(ChangedElementsOf(result1.row), 2);
  EXPECT_EQ(Staging(0, 0, 256, /*slot=*/0), shard0[0]);
  EXPECT_EQ(Staging(0, 0, 256, /*slot=*/1), shard1[0]);
  TF_ASSERT_OK_AND_ASSIGN(const delta::SegmentLayout layout,
                       delta::SegmentLayout::Create(256, 1, 8));
  const std::vector<uint32_t> raw_seg0 = Segment(0, 1, 256, 8, /*slot=*/0);
  const std::vector<uint32_t> raw_seg1 = Segment(0, 1, 256, 8, /*slot=*/1);
  TF_ASSERT_OK_AND_ASSIGN(const delta::ValidatedSegment segment0,
                       delta::ValidateSegment(layout, raw_seg0));
  TF_ASSERT_OK_AND_ASSIGN(const delta::ValidatedSegment segment1,
                       delta::ValidateSegment(layout, raw_seg1));
  EXPECT_EQ(segment0.entry_count(), 1);
  EXPECT_EQ(segment1.entry_count(), 2);
}

TEST_F(WeightSynchronizerFfiTest, DeltaShardThatMissedARoundHasNoBase) {
  std::vector<std::vector<uint8_t>> shard0 = {PatternBytes(256, 1)};
  std::vector<std::vector<uint8_t>> shard1 = {PatternBytes(256, 2)};
  ASSERT_TRUE(DeltaCall(0, shard0, {8}, {.new_generation = 1, .num_shards = 2})
                  .error.success());
  ASSERT_TRUE(DeltaCall(1, shard1, {8}, {.new_generation = 1, .num_shards = 2})
                  .error.success());
  // Only shard 0 takes part in generation 2.
  ASSERT_TRUE(
      DeltaCall(0, shard0, {8},
                {.base_generation = 1, .new_generation = 2, .num_shards = 2})
          .error.success());

  const DeltaCallOptions third = {
      .base_generation = 2, .new_generation = 3, .num_shards = 2};
  DeltaCallResult result0 = DeltaCall(0, shard0, {8}, third);
  DeltaCallResult result1 = DeltaCall(1, shard1, {8}, third);

  EXPECT_EQ(result0.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(result1.row[kDeltaRowStatus], kStatusNoBase);
}

TEST_F(WeightSynchronizerFfiTest, DeltaWithAllZeroCapacitiesAddsNoLayers) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(100, 1),
                                              PatternBytes(200, 2)};

  DeltaCallResult result =
      DeltaCall(0, layers, {0, 0}, {.base_generation = 1, .new_generation = 2});

  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(result.row[kDeltaRowSegments], 0);
  EXPECT_EQ(ChangedElementsOf(result.row), 0);
  EXPECT_EQ(StandardWs(0)->num_layers(), 2);
  EXPECT_EQ(Staging(0, 0, 100), layers[0]);
  EXPECT_EQ(Staging(0, 1, 200), layers[1]);
}

TEST_F(WeightSynchronizerFfiTest, DeltaSettingsArePartOfTheReuseCheck) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(100, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {8}, {.new_generation = 1}).error.success());
  WeightSynchronizerBase* ws = StandardWs(0);

  // Another capacity.
  DeltaCallResult other_capacity =
      DeltaCall(0, layers, {16}, {.new_generation = 2});
  EXPECT_EQ(other_capacity.error.errc(),
            xla::ffi::ErrorCode::kFailedPrecondition);
  EXPECT_THAT(other_capacity.error.message(),
              ::testing::HasSubstr("patch capacities"));

  // Delta turned off, through the handler without delta.
  int32_t shard_idx = 0;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  int32_t size = 100;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &size, {1});
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_U8, layers[0].data(), {100});
  std::vector<xla::ffi::AnyBuffer> anchors = {anchor_fixture.AsAnyBuffer()};
  std::vector<int32_t> row(6, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, row.data(), {6});
  xla::ffi::Error without_delta = TriggerWeightSynchronizerInitAndD2hHelper(
      shard_fixture.AsAnyBuffer(), sizes_fixture.AsAnyBuffer(), anchors,
      /*local_port=*/0, /*parallelism=*/1, /*num_layers=*/1,
      /*listener_port=*/0, /*num_shards=*/1, out_fixture.AsAnyBuffer());
  EXPECT_EQ(without_delta.errc(), xla::ffi::ErrorCode::kFailedPrecondition);
  EXPECT_THAT(without_delta.message(),
              ::testing::HasSubstr("patch capacities"));

  // The same settings again are accepted and keep the instance.
  DeltaCallResult same =
      DeltaCall(0, layers, {8}, {.base_generation = 1, .new_generation = 3});
  EXPECT_TRUE(same.error.success()) << same.error.message();
  EXPECT_EQ(same.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(StandardWs(0), ws);
}

TEST_F(WeightSynchronizerFfiTest, DeltaCannotBeAddedToAnInstanceWithoutIt) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(100, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {0}, {.new_generation = 1}).error.success());

  DeltaCallResult result = DeltaCall(0, layers, {8}, {.new_generation = 2});

  EXPECT_EQ(result.error.errc(), xla::ffi::ErrorCode::kFailedPrecondition);
  EXPECT_THAT(result.error.message(), ::testing::HasSubstr("patch capacities"));
}

TEST_F(WeightSynchronizerFfiTest, PlainD2hOfADeltaLayerDropsItsBase) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(128, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {8}, {.new_generation = 1}).error.success());
  // The single-layer D2H handler overwrites staging behind the delta state.
  std::vector<uint8_t> other = PatternBytes(128, 9);
  int32_t shard_idx = 0;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_U8, other.data(), {128});
  xla::ffi::Error d2h_error =
      TriggerD2HImpl(anchor_fixture.AsAnyBuffer(), shard_fixture.AsAnyBuffer(),
                     /*layer_idx=*/0, anchor_fixture.AsAnyBuffer());
  ASSERT_TRUE(d2h_error.success()) << d2h_error.message();
  ASSERT_EQ(Staging(0, 0, 128), other);

  DeltaCallResult result =
      DeltaCall(0, layers, {8}, {.base_generation = 1, .new_generation = 2});

  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(Staging(0, 0, 128), layers[0]);
}

TEST_F(WeightSynchronizerFfiTest, MultiD2hOfADeltaLayerDropsItsBase) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(128, 1)};
  ASSERT_TRUE(DeltaCall(0, layers, {8}, {.new_generation = 1}).error.success());

  std::vector<uint8_t> other = PatternBytes(128, 9);
  int32_t shard_idx = 0;
  int32_t start_layer = 0;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  FfiBufferFixture start_fixture(XLA_FFI_DataType_S32, &start_layer, {1});
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_U8, other.data(), {128});
  std::vector<XLA_FFI_ArgType> types = {XLA_FFI_ArgType_BUFFER};
  std::vector<void*> arg_ptrs = {&anchor_fixture.ffi_buf};
  XLA_FFI_Args args{sizeof(XLA_FFI_Args), nullptr, 1, types.data(),
                    arg_ptrs.data()};
  xla::ffi::RemainingArgs remaining(&args, 0);
  int32_t status_data = 0;
  FfiBufferFixture status_fixture(XLA_FFI_DataType_S32, &status_data, {1});

  xla::ffi::Error d2h_error = TriggerMultiD2HImpl(
      shard_fixture.AsAnyBuffer(), start_fixture.AsAnyBuffer(), remaining,
      status_fixture.AsAnyBuffer());
  ASSERT_TRUE(d2h_error.success()) << d2h_error.message();
  ASSERT_EQ(Staging(0, 0, 128), other);

  // Attempting to cover the appended delta patch layer (index 1) must fail.
  int32_t patch_start = 1;
  FfiBufferFixture patch_start_fixture(XLA_FFI_DataType_S32, &patch_start, {1});
  xla::ffi::Error patch_err = TriggerMultiD2HImpl(
      shard_fixture.AsAnyBuffer(), patch_start_fixture.AsAnyBuffer(), remaining,
      status_fixture.AsAnyBuffer());
  EXPECT_FALSE(patch_err.success());
  EXPECT_NE(patch_err.message().find("exceeds num_layers=1"), std::string::npos)
      << patch_err.message();

  DeltaCallResult result =
      DeltaCall(0, layers, {8}, {.base_generation = 1, .new_generation = 2});
  ASSERT_TRUE(result.error.success()) << result.error.message();
  EXPECT_EQ(result.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(Staging(0, 0, 128), layers[0]);
}

TEST_F(WeightSynchronizerFfiTest, DeltaRejectsMalformedArguments) {
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(100, 1),
                                              PatternBytes(100, 2)};

  // Fewer arrays than layers.
  EXPECT_EQ(
      DeltaCall(0, layers, {8, 8, 8}, {.new_generation = 1, .num_layers = 3})
          .error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  // A capacity list that does not match the layers (non-zero or all-zero).
  EXPECT_EQ(DeltaCall(0, layers, {8}, {.new_generation = 1}).error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(DeltaCall(0, layers, {0}, {.new_generation = 1}).error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(DeltaCall(0, layers, {8, -1}, {.new_generation = 1}).error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  // Negative slice_byte_sizes.
  EXPECT_EQ(DeltaCall(0, layers, {8, 8},
                      {.new_generation = 1, .raw_sizes = {-1, 100}})
                .error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  // Non-S32 metadata or output buffers.
  EXPECT_EQ(
      DeltaCall(0, layers, {8, 8},
                {.new_generation = 1, .capacities_dtype = XLA_FFI_DataType_F32})
          .error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(DeltaCall(0, layers, {8, 8},
                      {.new_generation = 1,
                       .generations_dtype = XLA_FFI_DataType_F32})
                .error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(DeltaCall(0, layers, {8, 8},
                      {.new_generation = 1, .out_dtype = XLA_FFI_DataType_F32})
                .error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  // An output row without room for the status columns.
  EXPECT_EQ(DeltaCall(0, layers, {8, 8}, {.new_generation = 1, .row_width = 10})
                .error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  // A generations operand of the wrong length, zero, or equal base and new.
  EXPECT_EQ(
      DeltaCall(0, layers, {8, 8}, {.raw_generations = {1, 2, 3}}).error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(DeltaCall(0, layers, {8, 8}, {.new_generation = 0}).error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(
      DeltaCall(0, layers, {8, 8}, {.base_generation = 0, .new_generation = 1})
          .error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(
      DeltaCall(0, layers, {8, 8}, {.base_generation = 5, .new_generation = 5})
          .error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  // Non-null empty patch_capacities_buf is rejected.
  EXPECT_EQ(DeltaCall(0, layers, {}, {.new_generation = 1}).error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  // Missing patch_element_sizes with non-zero capacity is rejected.
  EXPECT_THAT(
      WeightSynchronizerFfiManager::Default().GetOrCreateSynchronizer(
          FfiShardDescriptor{.shard_idx = 0}, /*listener_port=*/0,
          /*num_layers=*/2, /*parallelism=*/1, {100, 100}, /*local_port=*/0,
          /*num_shards=*/1, /*patch_capacities=*/{8, 0}),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("element size per layer")));
  // Delta-encoded layers require exact logical buffer size before instance
  // creation (both smaller and larger slice_byte_sizes are rejected, including
  // 0); non-delta layers still reject undersized buffers before creation.
  for (const std::vector<int32_t>& bad_sizes :
       {std::vector<int32_t>{80, 100}, std::vector<int32_t>{120, 100},
        std::vector<int32_t>{0, 100}, std::vector<int32_t>{100, 120}}) {
    DeltaCallResult bad = DeltaCall(
        0, layers, {8, 0}, {.new_generation = 1, .raw_sizes = bad_sizes});
    EXPECT_EQ(bad.error.errc(), xla::ffi::ErrorCode::kInvalidArgument)
        << "sizes=" << absl::StrJoin(bad_sizes, ",");
  }
  // None of them created an instance.
  EXPECT_EQ(StandardWs(0), nullptr);

  // Valid round followed by undersized, oversized (delta layer), or null device
  // buffers fails cleanly without discarding the staged generation.
  ASSERT_TRUE(
      DeltaCall(0, layers, {8, 0}, {.new_generation = 1}).error.success());
  std::vector<std::vector<uint8_t>> undersized = {PatternBytes(50, 1),
                                                  PatternBytes(100, 2)};
  EXPECT_EQ(
      DeltaCall(
          0, undersized, {8, 0},
          {.base_generation = 1, .new_generation = 2, .raw_sizes = {100, 100}})
          .error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  std::vector<std::vector<uint8_t>> oversized_delta = {PatternBytes(120, 1),
                                                       PatternBytes(100, 2)};
  EXPECT_EQ(
      DeltaCall(
          0, oversized_delta, {8, 0},
          {.base_generation = 1, .new_generation = 2, .raw_sizes = {100, 100}})
          .error.errc(),
      xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_EQ(DeltaCall(0, layers, {8, 0},
                      {.base_generation = 1,
                       .new_generation = 2,
                       .null_first_layer_data = true})
                .error.errc(),
            xla::ffi::ErrorCode::kInvalidArgument);
  // Non-delta layer (capacity 0) still accepts a larger backing buffer.
  std::vector<std::vector<uint8_t>> oversized_dense = {layers[0],
                                                       PatternBytes(120, 2)};
  DeltaCallResult after_bad = DeltaCall(
      0, oversized_dense, {8, 0},
      {.base_generation = 1, .new_generation = 2, .raw_sizes = {100, 100}});
  ASSERT_TRUE(after_bad.error.success()) << after_bad.error.message();
  EXPECT_EQ(after_bad.row[kDeltaRowStatus], kStatusOk);
}

TEST_F(WeightSynchronizerFfiTest,
       NonDeltaPreservesNumLayersWhenExtraSliceSizesPassed) {
  WeightSynchronizerFfiManager manager;
  const std::vector<size_t> extra_sizes = {1024, 2048};
  TF_ASSERT_OK_AND_ASSIGN(
      WeightSynchronizerBase * ws0,
      manager.GetOrCreateSynchronizer(
          FfiShardDescriptor{.shard_idx = 0}, /*listener_port=*/0,
          /*num_layers=*/1, /*parallelism=*/1, extra_sizes, /*local_port=*/0,
          /*num_shards=*/2));
  TF_ASSERT_OK_AND_ASSIGN(
      WeightSynchronizerBase * ws1,
      manager.GetOrCreateSynchronizer(
          FfiShardDescriptor{.shard_idx = 1}, /*listener_port=*/0,
          /*num_layers=*/1, /*parallelism=*/1, extra_sizes, /*local_port=*/0,
          /*num_shards=*/2));
  EXPECT_EQ(ws0, ws1);
  EXPECT_EQ(ws0->num_layers(), 1u);
  manager.Clear(/*delete_instances=*/true);
}

TEST_F(WeightSynchronizerFfiTest, DeltaSupportsF8E5M3FnuByStableEnumValue) {
  // Stable enum value of XLA_FFI_DataType_F8E5M3FNU (= 37), matched numerically
  // for compatibility with older pinned OSS XLA headers.
  constexpr auto kF8E5M3Fnu = static_cast<XLA_FFI_DataType>(37);
  const std::vector<int32_t> capacities = {8, 0};
  const std::vector<XLA_FFI_DataType> dtypes = {kF8E5M3Fnu, kF8E5M3Fnu};
  std::vector<std::vector<uint8_t>> layers = {PatternBytes(64, 1),
                                              PatternBytes(32, 2)};
  const std::vector<uint8_t> old_delta = layers[0];

  DeltaCallResult r0 = DeltaCall(0, layers, capacities,
                                 {.new_generation = 1, .layer_dtypes = dtypes});
  ASSERT_TRUE(r0.error.success()) << r0.error.message();
  EXPECT_EQ(r0.row[kDeltaRowStatus], kStatusNoBase);
  EXPECT_EQ(Staging(0, 1, 32), layers[1]);

  layers[0][5] ^= 0x3C;
  layers[0][63] ^= 0x01;
  layers[1][10] ^= 0xFF;
  DeltaCallResult r1 = DeltaCall(
      0, layers, capacities,
      {.base_generation = 1, .new_generation = 2, .layer_dtypes = dtypes});
  ASSERT_TRUE(r1.error.success()) << r1.error.message();
  EXPECT_EQ(r1.row[kDeltaRowStatus], kStatusOk);
  EXPECT_EQ(ChangedElementsOf(r1.row), 2);
  EXPECT_EQ(Staging(0, 1, 32), layers[1]);

  TF_ASSERT_OK_AND_ASSIGN(const delta::SegmentLayout layout,
                       delta::SegmentLayout::Create(64, 1, 8));
  const std::vector<uint32_t> seg = Segment(0, /*patch_layer=*/2, 64, 8);
  TF_ASSERT_OK_AND_ASSIGN(
      const delta::ValidatedSegment validated,
      delta::ValidateSegment(layout, seg,
                             {.base_generation = 1, .new_generation = 2}));
  std::vector<uint8_t> patched = old_delta;
  ABSL_ASSERT_OK(delta::ApplySegment(validated, absl::MakeSpan(patched),
                                     delta::MapIdentity));
  EXPECT_EQ(patched, layers[0]);
}

TEST_F(WeightSynchronizerFfiTest,
       DeltaAllZeroCapacitiesPreValidatesBuffersBeforeCopying) {
  std::vector<std::vector<uint8_t>> initial = {PatternBytes(64, 1),
                                               PatternBytes(64, 2)};
  ASSERT_TRUE(
      DeltaCall(0, initial, {0, 0}, {.new_generation = 1}).error.success());
  std::vector<std::vector<uint8_t>> bad = {PatternBytes(64, 9),
                                           PatternBytes(32, 8)};
  DeltaCallResult res = DeltaCall(
      0, bad, {0, 0},
      {.base_generation = 1, .new_generation = 2, .raw_sizes = {64, 64}});
  EXPECT_EQ(res.error.errc(), xla::ffi::ErrorCode::kInvalidArgument);
  // Layer 0 was not overwritten because layer 1 failed pre-validation.
  EXPECT_EQ(Staging(0, 0, 64), initial[0]);
}

std::string UnpackIpFromInt32s(const int32_t* words) {
  uint8_t raw[16];
  std::memcpy(raw, words, 16);
  bool is_v4_mapped = (raw[10] == 0xff && raw[11] == 0xff);
  for (int i = 0; i < 10; ++i) {
    if (raw[i] != 0) is_v4_mapped = false;
  }
  char buf[INET6_ADDRSTRLEN] = {0};
  if (is_v4_mapped) {
    inet_ntop(AF_INET, raw + 12, buf, sizeof(buf));
  } else {
    inet_ntop(AF_INET6, raw, buf, sizeof(buf));
  }
  return std::string(buf);
}

TEST_F(WeightSynchronizerFfiTest,
       ResolveControlPlaneIpPrefersEth0WhenClassifiedAsDataPlane) {
  // Simulates TPU_RAIDEN_DATA_NICS="eth0,eth2" where eth0 (10.11.3.60) and
  // eth2 (10.34.3.60) are classified as kDataPlane while eth1 (10.35.3.60) and
  // docker0 (172.17.0.1) are classified as kControlPlane.
  // Even for the NUMA-1 submanager whose data IP is 10.34.3.60 (eth2),
  // ResolveControlPlaneIp must return eth0's IP (10.11.3.60) so cpu-np
  // orchestrators can reach the listener.
  std::vector<HostNicAddress> nics = {
      {"docker0", "172.17.0.1", -1, NicClassification::kControlPlane},
      {"eth0", "10.11.3.60", 0, NicClassification::kDataPlane},
      {"eth1", "10.35.3.60", 0, NicClassification::kControlPlane},
      {"eth2", "10.34.3.60", 1, NicClassification::kDataPlane},
  };
  EXPECT_EQ(ResolveControlPlaneIp(nics, /*fallback_ip=*/"10.34.3.60",
                                  /*use_default_route_probe=*/false),
            "10.11.3.60");
}

TEST_F(WeightSynchronizerFfiTest,
       ResolveControlPlaneIpSkipsVirtualNicsAndFallsBackToPhysicalControlNic) {
  std::vector<HostNicAddress> nics = {
      {"lo", "127.0.0.1", -1, NicClassification::kControlPlane},
      {"docker0", "172.17.0.1", -1, NicClassification::kControlPlane},
      {"cilium_host", "10.0.1.1", -1, NicClassification::kControlPlane},
      {"enp0s1", "10.11.5.10", 0, NicClassification::kControlPlane},
      {"enp129s0", "10.34.5.10", 1, NicClassification::kDataPlane},
  };
  EXPECT_EQ(ResolveControlPlaneIp(nics, /*fallback_ip=*/"10.34.5.10",
                                  /*use_default_route_probe=*/false),
            "10.11.5.10");

  std::vector<HostNicAddress> only_virtual = {
      {"docker0", "172.17.0.1", -1, NicClassification::kControlPlane},
  };
  EXPECT_EQ(ResolveControlPlaneIp(only_virtual, /*fallback_ip=*/"10.34.5.10",
                                  /*use_default_route_probe=*/false),
            "10.34.5.10");
}

TEST_P(WeightSynchronizerFfiParamTest,
       TenElementOutputBufferPopulatesControlPlaneIp) {
  int32_t shard_idx = 0;
  FfiBufferFixture shard_idx_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  std::vector<int32_t> anchor(256, 7);
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, anchor.data(), {256});
  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});

  std::vector<int32_t> out_data(10, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {10});
  xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

  xla::ffi::Error err =
      CallInit(anchor_fixture.AsAnyBuffer(), shard_idx_fixture.AsAnyBuffer(),
               sizes_fixture.AsAnyBuffer(), /*local_port=*/0, /*parallelism=*/1,
               /*num_layers=*/1, out, /*listener_port=*/0, /*num_shards=*/1);
  ASSERT_TRUE(err.success()) << err.message();

  EXPECT_GT(out_data[4], 0);
  EXPECT_GT(out_data[5], 0);
  std::string data_ip = UnpackIpFromInt32s(out_data.data());
  std::string ctrl_ip = UnpackIpFromInt32s(out_data.data() + 6);
  EXPECT_FALSE(data_ip.empty());
  EXPECT_FALSE(ctrl_ip.empty());
  EXPECT_NE(ctrl_ip, "0.0.0.0");
}

TEST_P(WeightSynchronizerFfiParamTest, DescriptorNumaNodesSetShardPlacement) {
  std::vector<int32_t> anchor(256, 7);
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, anchor.data(), {256});
  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});
  std::vector<int32_t> out_data(5, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {5});

  // num_shards = 2: [shard_idx, local_slot, submanager_idx, global_shard_idx,
  // numa_0, numa_1].
  std::vector<int32_t> desc = {0, 0, 0, 0, 1, 0};
  FfiBufferFixture desc_fixture(XLA_FFI_DataType_S32, desc.data(), {6});
  xla::ffi::Error err = CallInit(
      anchor_fixture.AsAnyBuffer(), desc_fixture.AsAnyBuffer(),
      sizes_fixture.AsAnyBuffer(), /*local_port=*/0, /*parallelism=*/1,
      /*num_layers=*/1, out_fixture.AsAnyBuffer(), /*listener_port=*/-1,
      /*num_shards=*/2);
  ASSERT_TRUE(err.success()) << err.message();
  ASSERT_NE(StandardWs(0), nullptr);
  EXPECT_THAT(StandardWs(0)->shards(),
              ::testing::ElementsAre(
                  ::testing::Field(&transport::ShardInfo::numa_node, 1),
                  ::testing::Field(&transport::ShardInfo::numa_node, 0)));

  // A NUMA list shorter than num_shards is rejected.
  std::vector<int32_t> partial = {1, 1, 0, 1, 1};
  FfiBufferFixture partial_fixture(XLA_FFI_DataType_S32, partial.data(), {5});
  err = CallInit(anchor_fixture.AsAnyBuffer(), partial_fixture.AsAnyBuffer(),
                 sizes_fixture.AsAnyBuffer(), /*local_port=*/0,
                 /*parallelism=*/1, /*num_layers=*/1, out_fixture.AsAnyBuffer(),
                 /*listener_port=*/-1, /*num_shards=*/2);
  EXPECT_EQ(err.errc(), xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_THAT(err.message(), ::testing::HasSubstr("4 + num_shards"));
  EXPECT_EQ(StandardWs(1), nullptr);
}

TEST_P(WeightSynchronizerFfiParamTest, ReinitIsIdempotentAndRejectsConflicts) {
  std::vector<int32_t> anchor(256, 7);
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, anchor.data(), {256});
  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});
  int32_t shard_idx = 1;
  FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &shard_idx, {1});
  auto init = [&](std::vector<int32_t>& row, int32_t num_layers) {
    FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, row.data(), {6});
    return CallInit(anchor_fixture.AsAnyBuffer(), shard_fixture.AsAnyBuffer(),
                    sizes_fixture.AsAnyBuffer(), /*local_port=*/0,
                    /*parallelism=*/1, num_layers, out_fixture.AsAnyBuffer(),
                    /*listener_port=*/0, /*num_shards=*/2);
  };
  std::vector<int32_t> first(6, 0);
  xla::ffi::Error err = init(first, /*num_layers=*/1);
  ASSERT_TRUE(err.success()) << err.message();
  WeightSynchronizerBase* ws = StandardWs(1);
  ASSERT_NE(ws, nullptr);

  // Tunix re-runs init with identical arguments on every rebind.
  std::vector<int32_t> second(6, 0);
  err = init(second, /*num_layers=*/1);
  ASSERT_TRUE(err.success()) << err.message();
  EXPECT_EQ(StandardWs(1), ws);
  EXPECT_EQ(WeightSynchronizerFfiManager::Default().GetLocalSlot(1), 1);
  EXPECT_EQ(second, first);

  std::vector<int32_t> conflicting(6, 0);
  err = init(conflicting, /*num_layers=*/2);
  EXPECT_EQ(err.errc(), xla::ffi::ErrorCode::kFailedPrecondition);
  EXPECT_THAT(err.message(), ::testing::HasSubstr("num_layers 2"));
  EXPECT_EQ(StandardWs(1), ws);
}

TEST_P(WeightSynchronizerFfiParamTest, OutOfRangeLocalSlotIsInvalidArgument) {
  std::vector<int32_t> anchor(256, 7);
  FfiBufferFixture anchor_fixture(XLA_FFI_DataType_S32, anchor.data(), {256});
  int32_t slice_byte_size = 1024;
  FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32, &slice_byte_size, {1});
  std::vector<int32_t> desc = {0, /*local_slot=*/2};
  FfiBufferFixture desc_fixture(XLA_FFI_DataType_S32, desc.data(), {2});
  std::vector<int32_t> out_data(6, 0);
  FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
  xla::ffi::Error err = CallInit(
      anchor_fixture.AsAnyBuffer(), desc_fixture.AsAnyBuffer(),
      sizes_fixture.AsAnyBuffer(), /*local_port=*/0, /*parallelism=*/1,
      /*num_layers=*/1, out_fixture.AsAnyBuffer(), /*listener_port=*/-1,
      /*num_shards=*/2);
  EXPECT_EQ(err.errc(), xla::ffi::ErrorCode::kInvalidArgument);
  EXPECT_THAT(err.message(), ::testing::HasSubstr("local_slot 2"));
  EXPECT_EQ(StandardWs(0), nullptr);
}

INSTANTIATE_TEST_SUITE_P(FfiTypeTests, WeightSynchronizerFfiParamTest,
                         ::testing::Values(FfiType::kInit,
                                           FfiType::kInitAndD2h));

TEST(FfiShardDescriptorTest, FromSpanFillsMissingTrailingFieldsWithDefaults) {
  const std::vector<int32_t> full = {9, 1, 2, 40};
  for (size_t len = 1; len <= full.size(); ++len) {
    SCOPED_TRACE(len);
    TF_ASSERT_OK_AND_ASSIGN(
        FfiShardDescriptor desc,
        FfiShardDescriptor::FromSpan(absl::MakeConstSpan(full.data(), len),
                                     /*num_shards=*/4));
    EXPECT_EQ(desc.shard_idx, 9);
    EXPECT_EQ(desc.local_slot, len >= 2 ? 1 : -1);
    EXPECT_EQ(desc.submanager_idx, len >= 3 ? 2 : -1);
    EXPECT_EQ(desc.global_shard_idx, len >= 4 ? 40 : -1);
    EXPECT_TRUE(desc.slot_numa_nodes.empty());
  }
}

TEST(FfiShardDescriptorTest, FromSpanParsesSlotNumaNodes) {
  const std::vector<int32_t> raw = {5, 1, 1, 5, 0, 0, 1, -1};
  TF_ASSERT_OK_AND_ASSIGN(FfiShardDescriptor desc,
                          FfiShardDescriptor::FromSpan(raw, /*num_shards=*/4));
  EXPECT_EQ(desc.global_shard_idx, 5);
  EXPECT_THAT(desc.slot_numa_nodes, ::testing::ElementsAre(0, 0, 1, -1));
}

TEST(FfiShardDescriptorTest, FromSpanRejectsPartialOrOverlongNumaLists) {
  for (size_t len : {5, 7, 9}) {
    SCOPED_TRACE(len);
    const std::vector<int32_t> raw(len, 0);
    EXPECT_THAT(FfiShardDescriptor::FromSpan(raw, /*num_shards=*/4),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       ::testing::HasSubstr("4 + num_shards")));
  }
  const std::vector<int32_t> bad_node = {0, 0, 0, 0, 0, -2};
  EXPECT_THAT(FfiShardDescriptor::FromSpan(bad_node, /*num_shards=*/2),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("NUMA node -2")));
}

TEST(FfiShardDescriptorTest, EffectiveFieldsFallBackToShardIdx) {
  FfiShardDescriptor desc{.shard_idx = 9};
  EXPECT_EQ(desc.effective_submanager_idx(/*num_shards=*/4), 2);
  EXPECT_EQ(desc.effective_submanager_idx(/*num_shards=*/0), 0);
  EXPECT_EQ(desc.effective_global_shard(), 9);
  EXPECT_FALSE(desc.has_explicit_global());

  desc.submanager_idx = 3;
  desc.global_shard_idx = 40;
  EXPECT_EQ(desc.effective_submanager_idx(/*num_shards=*/4), 3);
  EXPECT_EQ(desc.effective_global_shard(), 40);
  EXPECT_TRUE(desc.has_explicit_global());
}

TEST(FfiShardDescriptorTest, FromSpanRejectsEmptyAndOutOfBoundsShardIdx) {
  EXPECT_THAT(FfiShardDescriptor::FromSpan({}, /*num_shards=*/1),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  const std::vector<int32_t> negative = {-1, 0};
  EXPECT_THAT(FfiShardDescriptor::FromSpan(negative, /*num_shards=*/1),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("out of bounds")));
  const std::vector<int32_t> too_large = {static_cast<int32_t>(kMaxShards)};
  EXPECT_THAT(FfiShardDescriptor::FromSpan(too_large, /*num_shards=*/1),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("out of bounds")));
}

TEST(FfiShardDescriptorTest, FromSpanRejectsOptionalFieldsBelowMinusOne) {
  const std::vector<std::string> names = {"local_slot", "submanager_idx",
                                          "global_shard_idx"};
  for (size_t i = 0; i < names.size(); ++i) {
    SCOPED_TRACE(names[i]);
    std::vector<int32_t> raw = {0, -1, -1, -1};
    raw[i + 1] = -2;
    EXPECT_THAT(FfiShardDescriptor::FromSpan(raw, /*num_shards=*/1),
                absl_testing::StatusIs(
                    absl::StatusCode::kInvalidArgument,
                    ::testing::HasSubstr(absl::StrCat(names[i], " -2"))));
  }
}

using IpBytes = std::array<uint8_t, 16>;

IpBytes BytesOf(const int32_t* words) {
  IpBytes bytes;
  std::memcpy(bytes.data(), words, bytes.size());
  return bytes;
}

TEST(ShardEndpointsTest, PackToSpanWritesWireLayoutForEveryWidth) {
  struct IpCase {
    std::string ip;
    IpBytes bytes;
  };
  // IPv4 is written IPv4-mapped (::ffff:a.b.c.d); IPv6 is written verbatim; an
  // empty IP is all zeros.
  const IpCase v4_data = {
      "10.1.2.3", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 1, 2, 3}};
  const IpCase v4_ctrl = {
      "10.9.8.7", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 9, 8, 7}};
  const IpCase v6_data = {
      "2001:0db8:0:0:0:0:0:1",
      {0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x01}};
  const IpCase v6_ctrl = {
      "fe80::2", {0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x02}};
  const IpCase empty = {"", {}};
  const std::vector<std::pair<IpCase, IpCase>> ip_pairs = {
      {v4_data, v4_ctrl}, {v6_data, v6_ctrl}, {empty, empty}};

  constexpr int32_t kSentinel = -7;
  for (size_t width : {5, 6, 10}) {
    for (const auto& [data, ctrl] : ip_pairs) {
      SCOPED_TRACE(absl::StrCat("width=", width, " data_ip=", data.ip));
      ShardEndpoints endpoints{.data_ip = data.ip,
                               .data_port = 1234,
                               .listener_port = 5678,
                               .control_ip = ctrl.ip};
      std::vector<int32_t> row(width, kSentinel);
      ABSL_ASSERT_OK(endpoints.PackToSpan(absl::MakeSpan(row)));
      EXPECT_EQ(BytesOf(row.data()), data.bytes);
      EXPECT_EQ(row[4], 1234);
      if (width >= 6) {
        EXPECT_EQ(row[5], 5678);
      }
      if (width >= 10) {
        EXPECT_EQ(BytesOf(row.data() + 6), ctrl.bytes);
      }
    }
  }
}

TEST(ShardEndpointsTest, RejectsRowsNarrowerThanFiveInts) {
  std::vector<int32_t> row(4, -7);
  ShardEndpoints endpoints{.data_ip = "10.1.2.3", .data_port = 1};
  EXPECT_THAT(endpoints.PackToSpan(absl::MakeSpan(row)),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("got 4")));
  EXPECT_EQ(row, std::vector<int32_t>(4, -7));
}

TEST_F(WeightSynchronizerFfiTest,
       DefaultManagerSharesInstancePerSubmanagerAndRegistersShards) {
  WeightSynchronizerFfiManager& manager =
      WeightSynchronizerFfiManager::Default();
  const std::vector<size_t> sizes = {1024};
  auto create = [&](int32_t shard_idx) {
    return manager.GetOrCreateSynchronizer(
        FfiShardDescriptor{.shard_idx = shard_idx}, /*listener_port=*/-1,
        /*num_layers=*/1, /*parallelism=*/1, sizes, /*local_port=*/0,
        /*num_shards=*/2);
  };
  // With num_shards = 2, shards 0 and 1 form submanager 0; shard 2 starts
  // submanager 1.
  TF_ASSERT_OK_AND_ASSIGN(WeightSynchronizerBase * ws0, create(0));
  TF_ASSERT_OK_AND_ASSIGN(WeightSynchronizerBase * ws1, create(1));
  TF_ASSERT_OK_AND_ASSIGN(WeightSynchronizerBase * ws2, create(2));
  EXPECT_EQ(ws1, ws0);
  EXPECT_NE(ws2, ws0);
  EXPECT_EQ(StandardWs(0), ws0);
  EXPECT_EQ(StandardWs(1), ws0);
  EXPECT_EQ(StandardWs(2), ws2);
  EXPECT_EQ(manager.GetSynchronizerForShard(-1), nullptr);
  EXPECT_EQ(manager.GetSynchronizerForShard(kMaxShards), nullptr);
  EXPECT_EQ(manager.GetLocalSlot(0), 0);
  EXPECT_EQ(manager.GetLocalSlot(1), 1);
  EXPECT_EQ(manager.GetLocalSlot(2), 0);

  // ClearSharedWsMap unregisters every shard but keeps instances alive.
  ClearSharedWsMap();
  EXPECT_EQ(StandardWs(0), nullptr);
  EXPECT_EQ(StandardWs(2), nullptr);
  EXPECT_EQ(ws0->num_shards(), 2);
  EXPECT_EQ(ws2->num_shards(), 2);
  delete ws0;
  delete ws2;
}

TEST_F(WeightSynchronizerFfiTest, ManagerClearWithDeleteResetsRegistration) {
  auto manager = std::make_unique<WeightSynchronizerFfiManager>();
  const std::vector<size_t> sizes = {1024};
  for (int32_t shard_idx : {0, 1}) {
    ABSL_ASSERT_OK(manager
                       ->GetOrCreateSynchronizer(
                           FfiShardDescriptor{.shard_idx = shard_idx},
                           /*listener_port=*/-1, /*num_layers=*/1,
                           /*parallelism=*/1, sizes,
                           /*local_port=*/0, /*num_shards=*/2)
                       .status());
  }
  ASSERT_NE(manager->GetSynchronizerForShard(0), nullptr);
  EXPECT_EQ(manager->GetSynchronizerForShard(1),
            manager->GetSynchronizerForShard(0));
  EXPECT_FALSE(manager->HasActiveListener());

  // The shared instance is deleted once even though two shards reference it.
  manager->Clear(/*delete_instances=*/true);
  EXPECT_EQ(manager->GetSynchronizerForShard(0), nullptr);
  EXPECT_EQ(manager->GetSynchronizerForShard(1), nullptr);
  std::vector<int32_t> row(10, 0);
  EXPECT_THAT(manager->WriteShardEndpoints(0, absl::MakeSpan(row)),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));

  // Re-registration after Clear creates a new instance; a descriptor without
  // local_slot takes slot shard_idx % num_shards.
  ABSL_ASSERT_OK(
      manager
          ->GetOrCreateSynchronizer(FfiShardDescriptor{.shard_idx = 1},
                                    /*listener_port=*/0, /*num_layers=*/1,
                                    /*parallelism=*/1, sizes, /*local_port=*/0,
                                    /*num_shards=*/2)
          .status());
  EXPECT_EQ(manager->GetLocalSlot(1), 1);
  EXPECT_TRUE(manager->HasActiveListener());
  manager->Clear(/*delete_instances=*/true);
  EXPECT_FALSE(manager->HasActiveListener());
}

// Data NICs on bindable loopback addresses: card A on NUMA node 0 and card B
// on NUMA node 1. None is a control-plane NIC.
constexpr char kCardA[] = "127.0.0.2";
constexpr char kCardB[] = "127.0.0.3";

std::vector<HostNicAddress> TwoSocketNics() {
  return {{"eth1", kCardA, 0, NicClassification::kDataPlane},
          {"eth2", kCardB, 1, NicClassification::kDataPlane}};
}

// Registers every local slot of submanager |submanager_idx| with |manager|,
// each slot passing the host's |slot_numa_nodes|, and returns the 10-int
// endpoint row of each slot.
absl::StatusOr<std::vector<std::vector<int32_t>>> RegisterHost(
    WeightSynchronizerFfiManager& manager, int32_t submanager_idx,
    const std::vector<int32_t>& slot_numa_nodes) {
  const int32_t num_shards = static_cast<int32_t>(slot_numa_nodes.size());
  std::vector<std::vector<int32_t>> rows;
  for (int32_t slot = 0; slot < num_shards; ++slot) {
    const int32_t shard_idx = submanager_idx * num_shards + slot;
    const FfiShardDescriptor desc{.shard_idx = shard_idx,
                                  .local_slot = slot,
                                  .submanager_idx = submanager_idx,
                                  .global_shard_idx = shard_idx,
                                  .slot_numa_nodes = slot_numa_nodes};
    ABSL_RETURN_IF_ERROR(manager
                             .GetOrCreateSynchronizer(
                                 desc, /*listener_port=*/-1, /*num_layers=*/1,
                                 /*parallelism=*/1, {1024}, /*local_port=*/0,
                                 num_shards)
                             .status());
    std::vector<int32_t>& row = rows.emplace_back(10, 0);
    ABSL_RETURN_IF_ERROR(
        manager.WriteShardEndpoints(shard_idx, absl::MakeSpan(row)));
  }
  return rows;
}

// Data IP (words 0..3) of every endpoint row.
std::vector<std::string> DataIps(
    const std::vector<std::vector<int32_t>>& rows) {
  std::vector<std::string> ips;
  for (const std::vector<int32_t>& row : rows) {
    ips.push_back(UnpackIpFromInt32s(row.data()));
  }
  return ips;
}

TEST(WeightSynchronizerFfiManagerNumaTest, SlotsReportTheDataNicOfTheirSocket) {
  struct Case {
    std::vector<int32_t> slot_numa_nodes;
    int32_t submanager_idx;
    std::vector<std::string> expected_data_ips;
  };
  const std::vector<Case> cases = {
      {{0, 0, 1, 1}, 0, {kCardA, kCardA, kCardB, kCardB}},
      {{1, 1, 0, 0}, 0, {kCardB, kCardB, kCardA, kCardA}},
      // Chips 4-7 of an 8-chip host whose upper half sits on socket 1.
      {{1, 1, 1, 1}, 1, {kCardB, kCardB, kCardB, kCardB}},
      // Unknown sockets fall back to the first data NIC.
      {{-1, -1, -1, -1}, 0, {kCardA, kCardA, kCardA, kCardA}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(absl::StrJoin(c.slot_numa_nodes, ","));
    WeightSynchronizerFfiManager manager(TwoSocketNics);
    TF_ASSERT_OK_AND_ASSIGN(
        std::vector<std::vector<int32_t>> rows,
        RegisterHost(manager, c.submanager_idx, c.slot_numa_nodes));
    EXPECT_EQ(DataIps(rows), c.expected_data_ips);
    const WeightSynchronizerBase* ws = manager.GetSynchronizerForShard(
        c.submanager_idx * static_cast<int32_t>(c.slot_numa_nodes.size()));
    ASSERT_NE(ws, nullptr);
    for (size_t slot = 0; slot < c.slot_numa_nodes.size(); ++slot) {
      EXPECT_EQ(ws->shards()[slot].numa_node, c.slot_numa_nodes[slot]);
    }
    manager.Clear(/*delete_instances=*/true);
  }
}

TEST(WeightSynchronizerFfiManagerNumaTest,
     SlotsOnDifferentSocketsReportTheSameControlIp) {
  // No NIC is a control-plane NIC, so the control IP falls back to an
  // instance-wide address rather than each slot's data NIC.
  WeightSynchronizerFfiManager manager(TwoSocketNics);
  TF_ASSERT_OK_AND_ASSIGN(std::vector<std::vector<int32_t>> rows,
                          RegisterHost(manager, /*submanager_idx=*/0,
                                       /*slot_numa_nodes=*/{0, 1}));
  ASSERT_THAT(DataIps(rows), ::testing::ElementsAre(kCardA, kCardB));
  EXPECT_EQ(UnpackIpFromInt32s(rows[0].data() + 6),
            UnpackIpFromInt32s(rows[1].data() + 6));
  manager.Clear(/*delete_instances=*/true);
}

// `GetOrCreateSynchronizer` arguments besides the descriptor.
struct InitArgs {
  int32_t num_shards = 4;
  int32_t num_layers = 1;
  int32_t parallelism = 1;
  std::vector<size_t> sizes = {1024};
  int32_t listener_port = -1;
  int32_t local_port = 0;
};

absl::StatusOr<WeightSynchronizerBase*> Register(
    WeightSynchronizerFfiManager& manager, const FfiShardDescriptor& desc,
    const InitArgs& args = {}) {
  return manager.GetOrCreateSynchronizer(
      desc, args.listener_port, args.num_layers, args.parallelism, args.sizes,
      args.local_port, args.num_shards);
}

TEST(WeightSynchronizerFfiManagerReuseTest,
     RecordsCallerShardIndicesForOutOfOrderArrivals) {
  // Host 0 with 4 chips that arrive in the order 2, 0, 3, 1. Per shard_idx,
  // each case lists the local slot and global shard index its descriptor
  // carries (only the first |width| descriptor elements are passed).
  struct Case {
    size_t width;
    std::array<int32_t, 4> slot;
    std::array<int32_t, 4> global;
  };
  const std::vector<Case> cases = {
      // Tunix destination: mesh position only, so slot = shard_idx % 4.
      {1, {0, 1, 2, 3}, {0, 1, 2, 3}},
      {3, {0, 1, 2, 3}, {0, 1, 2, 3}},
      // Torus ring order: mesh positions 2 and 3 sit in slots 3 and 2.
      {3, {0, 1, 3, 2}, {0, 1, 2, 3}},
      // Explicit global shard indices in permuted order.
      {4, {0, 1, 2, 3}, {0, 2, 1, 3}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(
        absl::StrCat("width=", c.width, " slots=", absl::StrJoin(c.slot, ",")));
    WeightSynchronizerFfiManager manager(TwoSocketNics);
    for (int32_t shard_idx : {2, 0, 3, 1}) {
      const std::vector<int32_t> raw = {shard_idx, c.slot[shard_idx], 0,
                                        c.global[shard_idx]};
      TF_ASSERT_OK_AND_ASSIGN(
          FfiShardDescriptor desc,
          FfiShardDescriptor::FromSpan(absl::MakeConstSpan(raw.data(), c.width),
                                       /*num_shards=*/4));
      ABSL_ASSERT_OK(Register(manager, desc).status());
    }
    const WeightSynchronizerBase* ws = manager.GetSynchronizerForShard(0);
    ASSERT_NE(ws, nullptr);
    for (int32_t shard_idx = 0; shard_idx < 4; ++shard_idx) {
      EXPECT_EQ(manager.GetSynchronizerForShard(shard_idx), ws);
      EXPECT_EQ(manager.GetLocalSlot(shard_idx),
                static_cast<size_t>(c.slot[shard_idx]));
      EXPECT_EQ(ws->global_shard_index(c.slot[shard_idx]), c.global[shard_idx]);
    }
    manager.Clear(/*delete_instances=*/true);
  }
}

TEST(WeightSynchronizerFfiManagerReuseTest,
     ConflictingReinitFailsAndLeavesRegistryUnchanged) {
  WeightSynchronizerFfiManager manager(TwoSocketNics);
  const FfiShardDescriptor shard0{.shard_idx = 0, .slot_numa_nodes = {0, 1}};
  TF_ASSERT_OK_AND_ASSIGN(WeightSynchronizerBase * ws,
                          Register(manager, shard0, {.num_shards = 2}));
  // Identical arguments, with or without the NUMA nodes, are accepted.
  EXPECT_THAT(Register(manager, shard0, {.num_shards = 2}),
              absl_testing::IsOkAndHolds(ws));
  EXPECT_THAT(Register(manager, {.shard_idx = 0}, {.num_shards = 2}),
              absl_testing::IsOkAndHolds(ws));

  struct Case {
    std::string message;
    FfiShardDescriptor desc;
    InitArgs args;
  };
  const std::vector<Case> cases = {
      {"bound to the instance of",
       {.shard_idx = 0},
       {.num_shards = 2, .local_port = -1}},
      {"Cannot re-initialize shard_idx 0 with num_layers 2",
       {.shard_idx = 0},
       {.num_shards = 2, .num_layers = 2}},
      // A new shard joining the instance with mismatched arguments.
      {"Cannot register shard_idx 1 with num_layers 2",
       {.shard_idx = 1},
       {.num_shards = 2, .num_layers = 2}},
      {"num_shards 4", {.shard_idx = 0}, {.num_shards = 4}},
      {"parallelism 2", {.shard_idx = 0}, {.num_shards = 2, .parallelism = 2}},
      {"slice_byte_sizes 2048",
       {.shard_idx = 0},
       {.num_shards = 2, .sizes = {2048}}},
      {"slot NUMA nodes 1,0",
       {.shard_idx = 0, .slot_numa_nodes = {1, 0}},
       {.num_shards = 2}},
      {"local slot 1", {.shard_idx = 0, .local_slot = 1}, {.num_shards = 2}},
      {"global shard index 5",
       {.shard_idx = 0, .global_shard_idx = 5},
       {.num_shards = 2}},
      // Shard 2 of submanager 0 maps to slot 2 % 2 = 0, which shard 0 holds.
      {"local slot 0 of the instance",
       {.shard_idx = 2, .submanager_idx = 0},
       {.num_shards = 2}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.message);
    EXPECT_THAT(Register(manager, c.desc, c.args),
                absl_testing::StatusIs(
                    absl::StatusCode::kFailedPrecondition,
                    ::testing::AllOf(::testing::HasSubstr(c.message),
                                     ::testing::HasSubstr(
                                         "destroy_weight_synchronizer()"))));
  }
  EXPECT_EQ(manager.GetSynchronizerForShard(0), ws);
  EXPECT_EQ(manager.GetSynchronizerForShard(1), nullptr);
  EXPECT_EQ(manager.GetSynchronizerForShard(2), nullptr);
  EXPECT_EQ(manager.GetLocalSlot(0), 0);
  EXPECT_EQ(ws->global_shard_index(0), 0);
  manager.Clear(/*delete_instances=*/true);
}

TEST(WeightSynchronizerFfiManagerReuseTest,
     RejectsOutOfRangeLocalSlotAndNumShards) {
  WeightSynchronizerFfiManager manager(TwoSocketNics);
  EXPECT_THAT(
      Register(manager, {.shard_idx = 0, .local_slot = 2}, {.num_shards = 2}),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("local_slot 2")));
  EXPECT_THAT(Register(manager, {.shard_idx = 0}, {.num_shards = 0}),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("num_shards")));
  EXPECT_EQ(manager.GetSynchronizerForShard(0), nullptr);
}

TEST(WeightSynchronizerFfiManagerReuseTest,
     InstanceKeyDistinguishesSubmanagersAndPorts) {
  WeightSynchronizerFfiManager manager(TwoSocketNics);
  // An arithmetic key of listener_port and submanager_idx would map these two
  // to the same instance.
  TF_ASSERT_OK_AND_ASSIGN(
      WeightSynchronizerBase * with_listener,
      Register(manager, {.shard_idx = 0, .submanager_idx = 999},
               {.num_shards = 1, .listener_port = 0}));
  TF_ASSERT_OK_AND_ASSIGN(
      WeightSynchronizerBase * without_listener,
      Register(manager, {.shard_idx = 1, .submanager_idx = 0},
               {.num_shards = 1}));
  EXPECT_NE(without_listener, with_listener);
  EXPECT_TRUE(with_listener->is_listener_active());
  EXPECT_FALSE(without_listener->is_listener_active());
  // A different local_port selects a different instance.
  TF_ASSERT_OK_AND_ASSIGN(
      WeightSynchronizerBase * other_local_port,
      Register(manager, {.shard_idx = 2, .submanager_idx = 0},
               {.num_shards = 1, .local_port = -1}));
  EXPECT_NE(other_local_port, without_listener);
  // Every negative port means "none", so -7 selects the same instance as -1.
  EXPECT_THAT(Register(manager, {.shard_idx = 2, .submanager_idx = 0},
                       {.num_shards = 1, .local_port = -7}),
              absl_testing::IsOkAndHolds(other_local_port));

  // Positive ports are offset by the submanager index, so listener_port P - 1
  // of submanager 1 and listener_port P of submanager 0 both derive port P.
  const int32_t port = tsl::testing::PickUnusedPortOrDie();
  ABSL_ASSERT_OK(Register(manager, {.shard_idx = 3, .submanager_idx = 1},
                          {.num_shards = 1, .listener_port = port - 1})
                     .status());
  EXPECT_THAT(Register(manager, {.shard_idx = 4, .submanager_idx = 0},
                       {.num_shards = 1, .listener_port = port}),
              absl_testing::StatusIs(
                  absl::StatusCode::kFailedPrecondition,
                  ::testing::HasSubstr("same listener or data port")));
  EXPECT_EQ(manager.GetSynchronizerForShard(4), nullptr);
  manager.Clear(/*delete_instances=*/true);
}

TEST(WeightSynchronizerFfiManagerReuseTest,
     MultiH2dCountsEachShardOnceAndClearResetsCounts) {
  WeightSynchronizerFfiManager manager(TwoSocketNics);
  for (int32_t shard_idx : {0, 1, 0}) {
    ABSL_ASSERT_OK(
        Register(manager, {.shard_idx = shard_idx}, {.num_shards = 2})
            .status());
  }
  // A round is two completions; counting the re-initialized shard 0 twice
  // would make it three.
  EXPECT_FALSE(manager.RecordMultiH2dCompletion(/*num_shards=*/2));
  EXPECT_TRUE(manager.RecordMultiH2dCompletion(/*num_shards=*/2));
  EXPECT_FALSE(manager.RecordMultiH2dCompletion(/*num_shards=*/2));

  manager.Clear(/*delete_instances=*/true);
  ABSL_ASSERT_OK(
      Register(manager, {.shard_idx = 0}, {.num_shards = 2}).status());
  EXPECT_FALSE(manager.RecordMultiH2dCompletion(/*num_shards=*/2));
  EXPECT_TRUE(manager.RecordMultiH2dCompletion(/*num_shards=*/2));
  manager.Clear(/*delete_instances=*/true);
}

TEST_F(WeightSynchronizerFfiTest, InitAndD2hRespectsBatchLimitEnvVars) {
  constexpr int kNumLayers = 10;
  constexpr int kSliceElements = 16;
  constexpr int32_t kSliceByteSize = kSliceElements * sizeof(int32_t);
  constexpr int32_t kGlobalShard = 0;

  auto run_and_verify = [&](const char* layers_env, const char* bytes_env) {
    WeightSynchronizerFfiManager::Default().Clear(/*delete_instances=*/true);
    ClearSharedWsMap();
    ScopedEnvVar layers_guard("RAIDEN_MAX_IN_FLIGHT_D2H_LAYERS", layers_env);
    ScopedEnvVar bytes_guard("RAIDEN_MAX_IN_FLIGHT_D2H_BYTES", bytes_env);

    std::vector<int32_t> slice_byte_sizes(kNumLayers, kSliceByteSize);
    FfiBufferFixture sizes_fixture(XLA_FFI_DataType_S32,
                                   slice_byte_sizes.data(), {kNumLayers});
    std::vector<std::vector<int32_t>> layer_data(
        kNumLayers, std::vector<int32_t>(kSliceElements));
    for (int l = 0; l < kNumLayers; ++l) {
      for (int i = 0; i < kSliceElements; ++i) {
        layer_data[l][i] = l * 100 + i;
      }
    }

    int32_t global_shard = kGlobalShard;
    FfiBufferFixture shard_fixture(XLA_FFI_DataType_S32, &global_shard, {1});

    std::vector<FfiBufferFixture> anchor_fixtures;
    std::vector<xla::ffi::AnyBuffer> jax_arrays;
    anchor_fixtures.reserve(kNumLayers);
    jax_arrays.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
      anchor_fixtures.emplace_back(XLA_FFI_DataType_S32, layer_data[l].data(),
                                   std::vector<int64_t>{kSliceElements});
      jax_arrays.push_back(anchor_fixtures.back().AsAnyBuffer());
    }

    std::vector<int32_t> out_data(6, 0);
    FfiBufferFixture out_fixture(XLA_FFI_DataType_S32, out_data.data(), {6});
    xla::ffi::Result<xla::ffi::AnyBuffer> out = out_fixture.AsAnyBuffer();

    xla::ffi::Error err = TriggerWeightSynchronizerInitAndD2hHelper(
        shard_fixture.AsAnyBuffer(), sizes_fixture.AsAnyBuffer(), jax_arrays,
        /*local_port=*/0, /*parallelism=*/1, kNumLayers, /*listener_port=*/0,
        /*num_shards=*/1, out);
    ASSERT_TRUE(err.success()) << "InitAndD2h failed: " << err.message();

    WeightSynchronizerBase* ws = StandardWs(kGlobalShard);
    ASSERT_NE(ws, nullptr);
    for (int l = 0; l < kNumLayers; ++l) {
      TF_ASSERT_OK_AND_ASSIGN(
          absl::Span<const uint8_t> host_buf,
          std::as_const(*ws)
              .GetHostBufferWithLocalIndex(l, /*local_slot=*/0)
              .Await());
      ASSERT_GE(host_buf.size(), kSliceElements * sizeof(int32_t));
      const int32_t* host_data =
          reinterpret_cast<const int32_t*>(host_buf.data());
      for (int i = 0; i < kSliceElements; ++i) {
        EXPECT_EQ(host_data[i], layer_data[l][i]);
      }
    }
  };

  run_and_verify("2", "128");
  run_and_verify("0", "0");
  run_and_verify("not_a_number", "-1");
}

}  // namespace
}  // namespace weight_sync
}  // namespace tpu_raiden

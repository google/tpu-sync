# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Encodes delta sync patch segments ("RDLT") for JAX and Torch API tests.

Mirrors the sender-side wire format of `tpu_sync/weight_sync/delta` closely
enough for receiver tests: one directory page and 1-byte elements.
"""

import struct

RDLT_MAGIC = 0x544C4452  # "RDLT"
RDLT_VERSION = 1
RDLT_HEADER_WORDS = 16
RDLT_STATUS_OK = 0
_CRC32C_POLY = 0x82F63B78


def crc32c(data: bytes) -> int:
  """CRC-32C (Castagnoli) of `data`, as the segment header stores it."""
  crc = 0xFFFFFFFF
  for byte in data:
    crc ^= byte
    for _ in range(8):
      crc = (crc >> 1) ^ _CRC32C_POLY if (crc & 1) else (crc >> 1)
  return crc ^ 0xFFFFFFFF


def segment_words(capacity: int) -> int:
  """32-bit words in a one-page segment of `capacity` entries."""
  return RDLT_HEADER_WORDS + 1 + capacity


def encode_i8_segment(
    *,
    base_gen: int,
    new_gen: int,
    shard_elements: int,
    capacity: int,
    entries: list[tuple[int, int]],
) -> bytes:
  """Encodes one 1-byte-element patch segment with a single directory page.

  Args:
    base_gen: Generation (transfer uuid) the patch applies on top of.
    new_gen: Generation the patch produces.
    shard_elements: Elements in the sender shard the segment covers.
    capacity: Entry slots per segment, as configured on both ends.
    entries: `(element_index, value)` pairs within the sender shard.

  Returns:
    The little-endian segment, `4 * segment_words(capacity)` bytes long.
  """
  num_pages = 1
  words = [0] * segment_words(capacity)
  words[0] = RDLT_MAGIC
  words[1] = RDLT_VERSION
  words[2] = 1  # element_size = 1 byte
  words[3] = RDLT_STATUS_OK
  words[4] = base_gen & 0xFFFFFFFF
  words[5] = (base_gen >> 32) & 0xFFFFFFFF
  words[6] = new_gen & 0xFFFFFFFF
  words[7] = (new_gen >> 32) & 0xFFFFFFFF
  words[8] = shard_elements & 0xFFFFFFFF
  words[9] = (shard_elements >> 32) & 0xFFFFFFFF
  words[10] = capacity
  words[11] = len(entries)
  words[12] = len(entries) & 0xFFFFFFFF
  words[13] = (len(entries) >> 32) & 0xFFFFFFFF
  words[14] = num_pages
  words[16] = len(entries)  # directory[0]
  for i, (idx, val) in enumerate(entries):
    words[17 + i] = ((idx & 0xFFFFFF) << 8) | (val & 0xFF)

  def pack(ws: list[int]) -> bytes:
    return struct.pack(f"<{len(ws)}I", *ws)

  crc_bytes = pack(words[:15]) + pack(
      words[RDLT_HEADER_WORDS : RDLT_HEADER_WORDS + num_pages + len(entries)]
  )
  words[15] = crc32c(crc_bytes)
  return pack(words)

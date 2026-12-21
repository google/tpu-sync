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

"""Raiden KV Cache Store API for PyTorch."""

from typing import Any, Callable, Sequence

from tpu_sync.api.torch import torch_tpu_common_loader

torch_tpu_common_loader.load_torch_tpu_common()

# pylint: disable=g-import-not-at-top
from tpu_sync.api.torch import torch_abi

_impl = torch_abi.load_extension(
    "tpu_sync.frameworks.torch",
    "_tpu_raiden_torch",
)
# pylint: enable=g-import-not-at-top


from tpu_sync.api import common

BlockStatus = common.BlockStatus
LookupMatchMode = common.LookupMatchMode
RaidenId = getattr(_impl, "RaidenId", common.RaidenId)

# Mirrors the extension's capability marker, which out-of-tree connectors
# probe directly: True when the store composes a per-worker KVTransferSpec
# for workers that register different block arrays (e.g. pipeline stages).
SUPPORTS_PER_WORKER_KV_TRANSFER_SPEC = bool(
    _impl.kv_cache_store_supports_per_worker_kv_transfer_spec
)


class RaidenBlockId:
  """Wrapper around compiled C++ RaidenBlockId."""

  def __init__(
      self,
      raiden_id: RaidenId | None = None,
      host_block_id: int = -1,
      status: BlockStatus = BlockStatus.INIT,
      device_block_id: int = -1,
      impl: Any = None,
  ):
    if impl is not None:
      self._impl = impl
    else:
      if raiden_id is None:
        raiden_id = RaidenId()
      raw_raiden_id = (
          raiden_id._impl if hasattr(raiden_id, "_impl") else raiden_id  # pylint: disable=protected-access
      )
      # Map Python enum to C++ enum
      status_val = getattr(_impl.BlockStatus, status.name)
      self._impl = _impl.RaidenBlockId(
          raw_raiden_id,
          host_block_id,
          device_block_id,
          status_val,
      )

  @property
  def raiden_id(self) -> RaidenId:
    return self._impl.raiden_id

  @property
  def host_block_id(self) -> int:
    return self._impl.host_block_id

  @property
  def device_block_id(self) -> int:
    return self._impl.device_block_id

  @property
  def status(self) -> BlockStatus:
    return BlockStatus[self._impl.status.name]

  @property
  def job_name(self) -> str:
    return self.raiden_id.job_name

  @property
  def job_replica_id(self) -> str:
    return self.raiden_id.job_replica_id

  @property
  def data_name(self) -> str:
    return self.raiden_id.data_name

  @property
  def data_replica_idx(self) -> int:
    return self.raiden_id.data_replica_idx

  def __repr__(self) -> str:
    return (
        f"RaidenBlockId(raiden_id={self.raiden_id},"
        f" host_block_id={self.host_block_id},"
        f" device_block_id={self.device_block_id}, status={self.status})"
    )


class KVCacheStore:
  """Wrapper around compiled C++ KVCacheStore.

  THE THREE WORKFLOWS

  The surface exists to serve exactly three flows. Every pin is granted by one
  call and consumed by one call, so you never balance pins by hand:

    1. Read what is cached:     lookup() -> load()
         lookup() pins each hash it returns; a successful LOCAL load() spends
         that pin. A REMOTE hit is not pinned and a remote load() spends
         nothing -- a registry-only hit never entered the local cache, and a
         peer load records nothing locally either.

    2. Cache something new:     insert() -> save()
         insert() pins what it takes; a successful save() spends it.

    3. Hand a block to a peer:  lookup() -> save(dst)
         The block must already be host-resident here, so lookup() finds it
         locally and pins it, and the successful remote save() spends that pin.

  Flows 1 and 2 never collide over a hash: lookup() returns hits, insert()
  takes the misses, so the sets are disjoint and nothing is pinned twice.

  A FAILED operation does not spend the pin. Retrying, or giving up with
  release(), is your decision -- unpinning under a retry would leave the block
  evictable while you still believed you held it.

  Eviction is not part of any of this. The store reclaims space itself when an
  operation needs a host block; there is no caller-driven removal.
  """

  def __init__(
      self,
      capacity: int,
      global_registry_address: str = "",
      raiden_id: RaidenId | None = None,
      *,
      num_shards: int,
      store_server_ip: str,
      shard_size_bytes: int = 0,
      raiden_controller_port: int = 0,
      expected_worker_count: int = 0,
      kv_pool_group: str = "",
      secondary_backend_configs: Sequence[Any] = (),
  ):
    """Creates a KVCacheStore.

    Every store has a RaidenController (num_shards >= 1) and a
    store_server_ip; there is no controller-less or unpublished
    configuration. Same-host use: "127.0.0.1".
    num_shards and store_server_ip have no default and must be passed by
    keyword -- there is no value for either that is valid to fall into by
    omission.

    The store monitor (heartbeats to the global registry) and its evict
    sweep (demoting cold blocks to higher-tier peer stores under memory
    pressure) are configured through environment variables, not arguments:
      RAIDEN_ENABLE_STORE_MONITOR       "true"/"1" runs the monitor
      RAIDEN_ENABLE_EVICT_SWEEP         "true"/"1" runs the evict sweep
                                        (requires the monitor)
      RAIDEN_STORE_MONITOR_HEARTBEAT_S  heartbeat period, whole seconds
      RAIDEN_EVICT_SWEEP_PERIOD_S       sweep fallback period, whole seconds
      RAIDEN_EVICT_LOW_WATERMARK        free-block ratio in (0, 1) below
                                        which the sweep starts demoting
      RAIDEN_EVICT_HIGH_WATERMARK       free-block ratio at which it stops
    Unset numeric values mean the built-in defaults. The switches only take
    effect when global_registry_address is set; a registry-less store
    ignores them, so one fleet-wide environment block is safe.

    Args:
      capacity: Maximum number of cache blocks this store can hold.
      global_registry_address: Address of the global registry service; empty
        for a standalone local store.
      raiden_id: Optional RaidenId identifying this store instance.
      num_shards: Shard count for this store's RaidenController; must be
        >= 1.
      store_server_ip: IP that peers use to reach this store. Bind-and-
        advertise: this store's KVCacheStoreService and RaidenController both
        bind it, and it is the host published to the global registry. Must be
        an IP (or hostname) this process can bind -- not empty, not a
        wildcard.
      shard_size_bytes: Size in bytes of each shard buffer; 0 uses default.
      raiden_controller_port: Port for this store's RaidenController; 0 lets
        gRPC choose. Note that the IP address of the controller reuses
        store_server_ip.
      expected_worker_count: When > 0, constructor blocks until that many
        workers have registered with the controller (times out and throws after
        RAIDEN_EXPECTED_WORKERS_TIMEOUT_S, default 120s). With a global
        registry, their node_ids must then form the dense range
        [0, expected_worker_count) (see KVCacheManager's node_id); the
        constructor raises otherwise.
      kv_pool_group: KV pool group this store's KVTransferSpec is published
        under in global registry; empty falls back to raiden_id.job_name.
      secondary_backend_configs: Optional sequence of BackendConfig instances
        (e.g. persistent storage) to register with this store coordinator at
        initialization for offload and recall operations. Pass the same
        BackendConfig objects given to every KVCacheManager(backend_configs=).
        The posix backend derives its storage topology from `parallelism`:
        declare the same axes and sizes (`<axis>_size`) as the workers. Ranks
        are ignored. An invalid config fails construction.
    """
    raw_raiden_id = RaidenId()
    if raiden_id is not None:
      raw_raiden_id = (
          raiden_id._impl if hasattr(raiden_id, "_impl") else raiden_id  # pylint: disable=protected-access
      )
    self._impl = _impl.KVCacheStore(
        capacity=capacity,
        global_registry_address=global_registry_address,
        raiden_id=raw_raiden_id,
        num_shards=num_shards,
        shard_size_bytes=shard_size_bytes,
        store_server_ip=store_server_ip,
        raiden_controller_port=raiden_controller_port,
        expected_worker_count=expected_worker_count,
        kv_pool_group=kv_pool_group,
        secondary_backend_configs=list(secondary_backend_configs),
    )

  @property
  def raiden_id(self) -> RaidenId:
    """Returns the RaidenId associated with this store."""
    return self._impl.raiden_id

  @property
  def raiden_controller_address(self) -> str:
    return self._impl.raiden_controller_address

  @property
  def store_server_address(self) -> str:
    """\"host:port\" published to the global registry, or \"\" if undiscoverable."""
    return self._impl.store_server_address

  def lookup(
      self,
      block_hashes: list[bytes],
      enable_global: bool = False,
      pin_found: bool = True,
      host_resident_only: bool = False,
      mode: LookupMatchMode = LookupMatchMode.PREFIX,
  ) -> list[tuple[bytes, RaidenBlockId]]:
    """Checks the LRU directory and secondary storage tiers for cached blocks.

    PINS every local hash it returns by default (pin_found=True), one pin each,
    so the answer cannot be evicted between being given and being used. The
    operation the caller goes on to perform consumes that pin: load() drops it
    on a successful local load, and save() drops it on success.

    A caller that does neither -- one that only wants to OBSERVE what is
    resident -- should pass pin_found=False rather than lookup() followed by
    release(): a pin/unpin round trip moves the entry through the pinned list
    and back, which reorders the LRU.

    Locally cached hits are pinned. Hashes resolved only through the global
    registry or secondary storage are not: there is no local host block here to
    hold.

    ONE ANSWER CAN MIX SOURCES: local host (HOST / HOST_AND_HBM), then peers
    (REMOTE -- only with enable_global, possibly several peers), then secondary
    storage (SHARED_STORAGE, probed for unresolved hashes whatever enable_global
    is, unless host_resident_only=True). Only local hits are pinned. Route by
    status:
      HOST / HOST_AND_HBM     -> load()         consumes the lookup pin
      REMOTE, SHARED_STORAGE  -> read_remote()  no pin; one call per peer, and
                                                the storage hits may join any
                                                of them (or go alone)

    Args:
      block_hashes: Incoming block hashes to check.
      enable_global: Whether to fallback to global registry on miss. Defaults to
        False; the fallback is a blocking RPC.
      pin_found: Whether to pin every local hit. Defaults to True. Pass False to
        observe residency without acquiring anything.
      host_resident_only: Whether to match only blocks physically resident in
        local host DRAM (HOST / HOST_AND_HBM), excluding HBM-only entries and
        skipping secondary storage tiers. Cannot be combined with
        enable_global=True. Defaults to False.
      mode: Controls how `block_hashes` are matched. `LookupMatchMode.PREFIX`
        (default) returns the longest contiguous prefix of hits starting at
        index 0, halting at the first miss. `LookupMatchMode.SUBSET` checks
        every hash independently across host RAM and secondary storage tiers,
        skipping misses and returning all matches in input order (or
        snapshotting host RAM when `block_hashes` is empty).
        `LookupMatchMode.SUBSET` cannot be combined with `enable_global=True`.

    Returns:
      A list of tuples containing the block hash and the matching
      RaidenBlockId replica (contiguous prefix in `LookupMatchMode.PREFIX`, or
      all matching entries in input order in `LookupMatchMode.SUBSET`).

    Raises:
      RuntimeError: if the underlying lookup failed outright (a backend
        error, or an invalid option combination such as
        host_resident_only=True or mode=LookupMatchMode.SUBSET with
        enable_global=True).
    """
    if mode == LookupMatchMode.PREFIX:
      raw_res = self._impl.lookup(
          block_hashes, enable_global, pin_found, host_resident_only
      )
    else:
      mode_val = getattr(_impl.LookupMatchMode, mode.name)
      raw_res = self._impl.lookup(
          block_hashes, enable_global, pin_found, host_resident_only, mode_val
      )
    final_res = []
    for hash_val, raw_slice in raw_res:
      final_res.append((hash_val, RaidenBlockId(impl=raw_slice)))
    return final_res

  def insert(
      self,
      block_hashes: list[bytes],
      slices: list[RaidenBlockId],
      on_host: bool,
  ) -> bool:
    """Caches sharded buffers into host-RAM/HBM backing store, PINNING them.

    Existing hashes are pinned in place; new ones are inserted and pinned. New
    items go in reverse order so that tail blocks are evicted first.

    All-or-nothing, and it does NOT evict to make room: if there is not enough
    free space for the new hashes it unpins whatever it already pinned and
    returns False, leaving the cache exactly as it found it. Making room is the
    store's own business, not something an insert does on your behalf.

    PIN CONTRACT: the pin this grants is what a subsequent save() consumes.
    Call it with hashes lookup() reported as misses -- the two take disjoint
    sets, which is why no hash ends up pinned twice.

    LOCAL entries only. The LRU cache holds blocks resident on THIS node; a
    REMOTE slice names a block on another node and is refused. If any slice
    in the batch has status REMOTE the call raises ValueError and nothing is
    inserted or pinned.

    Args:
      block_hashes: Incoming block hashes to insert.
      slices: List of RaidenBlockId, one for each block hash.
      on_host: Whether the slices are located in host memory.

    Returns:
      bool: whether the whole operation succeeded.

    Raises:
      ValueError: if any slice in the batch has status REMOTE.
    """
    raw_slices = []
    for s in slices:
      if isinstance(s, RaidenId):
        s = RaidenBlockId(raiden_id=s)
      raw_slices.append(s._impl)  # pylint: disable=protected-access
    return self._impl.insert(block_hashes, raw_slices, on_host)

  def capacity(self) -> int:
    """Returns the maximum capacity of the store in blocks."""
    return self._impl.capacity()

  def release(self, block_hashes: list[bytes]) -> None:
    """Releases previously pinned block hashes.

    Released hashes become eligible for LRU eviction when capacity is
    exceeded. The cache holds LOCAL entries only -- insert() enforces that --
    so release needs no status handling.

    Args:
      block_hashes: List of block hashes to release.
    """
    self._impl.release(block_hashes)

  def evict(self, block_hashes: list[bytes]) -> int:
    """Evicts unpinned host-resident blocks by their block hashes.

    Erases matching unpinned blocks in HOST or HOST_AND_HBM status, releases
    their host slots, unregisters them from the global registry, and
    synchronously invokes any registered eviction callback before returning.

    Args:
      block_hashes: List of block hashes to evict.

    Returns:
      Number of successfully evicted host blocks.
    """
    return int(self._impl.evict(block_hashes))

  def save(
      self,
      block_hashes: list[bytes],
      dst_raiden_id: RaidenId | None = None,
  ) -> bool:
    """Saves blocks asynchronously, either locally or to a peer.

    Where to depends on dst_raiden_id:
      omitted -- LOCAL save, device (HBM) to host (DRAM). Each block must have
                 status HBM here -- one already on host has nothing to save.
      given   -- REMOTE save: offer the blocks to that peer, which takes its
                 own copy. Each block must already be HOST-resident here,
                 because the bytes are pulled out of host DRAM. There is no
                 two-hop: a block only in HBM must be saved locally first.

    Both kinds are polled with poll_save_status().

    PIN CONTRACT: every hash must be pinned on entry -- lookup() grants that
    pin for a remote save, insert() for a local one -- and a SUCCESSFUL save
    consumes exactly one pin per hash. Do not release afterwards. A FAILED
    save does not consume it: the entry stays pinned so you can retry or
    release deliberately.

    A remote save also takes a SEPARATE internal pin for as long as the
    destination may still be reading. That one is not yours.

    A remote save requires a global registry at both ends -- that is how the
    destination is resolved, and how the blocks become reachable once they
    land.

    IMPORTANT: a remote destination allocates landing blocks from FREE blocks
    only and never evicts to make room, so a peer whose cache is warm refuses
    every offer. Destination-side eviction is separate, unimplemented work.

    Args:
      block_hashes: List of block hashes to save.
      dst_raiden_id: Omit for a local save; pass a peer to offer them to it.

    Returns:
      True if successfully launched, False if validation failed. For a remote
      save a True return does NOT mean the peer has the blocks -- poll for
      that.
    """
    raw_dst = (
        None
        if dst_raiden_id is None
        else (
            dst_raiden_id._impl
            if hasattr(dst_raiden_id, "_impl")
            else dst_raiden_id
        )
    )
    return self._impl.save(block_hashes, raw_dst)

  def load(
      self,
      block_hashes: list[bytes],
      device_block_ids: list[int],
      slices: list[RaidenBlockId] | None = None,
  ) -> bool:
    """Asynchronously loads KV cache blocks to device (HBM), either from local
    host DRAM, a peer, or shared storage (if `slices` is provided).

    If `slices` is None, this is LOCAL-ONLY: a hash whose cached entry has
    status REMOTE is refused (the call returns False) -- passing `slices` is
    the only way to load from a peer or shared storage.
    If `slices` is provided, it handles loading from local host DRAM, a peer, or shared storage.

    A single instance of the load call should not mix local and non-local sources.
    All HOST / HOST_AND_HBM slices load from local host DRAM. All REMOTE (one peer)
    and/or SHARED_STORAGE slices are handled exactly as read_remote(). Mixing local
    and non-local slices is refused (returns False).

    `device_block_ids` is the destination and must name one device block per hash.

    PIN CONTRACT:
      local source  -- every hash must be pinned on entry (lookup() is what
                       normally grants that pin), and a SUCCESSFUL load
                       consumes exactly one pin per hash. Do not release
                       afterwards. A FAILED load does not consume it: the entry
                       stays pinned so you can retry, or release it
                       deliberately. Giving up is your decision, not the
                       store's.
      non-local     -- (REMOTE / SHARED_STORAGE) no pin is required and none is
                       consumed, exactly as read_remote(). lookup() never pins
                       peer or storage hits. A recalled storage block is kept
                       in this store's host cache as an unpinned HOST_AND_HBM
                       entry; a peer load records nothing.

    A load from a peer records NOTHING locally: no host copy is kept, so a
    later lookup() of that hash is still a miss. Your own block manager is what
    remembers you already own the device block.

    Remote loads re-resolve hashes at the peer, ignoring the rest of `slices`.

    Args:
      block_hashes: List of block hashes to load.
      device_block_ids: Destination device block IDs, one per hash.
      slices: Optional pre-resolved RaidenBlockIds.

    Returns:
      True if successfully launched, False if validation failed. Launching is
      not completion: poll_load_status() reports whether the transfer landed.
    """
    if slices is None:
      return self._impl.load(block_hashes, device_block_ids)
    raw_slices = []
    for s in slices:
      if isinstance(s, RaidenId):
        s = RaidenBlockId(raiden_id=s)
      raw_slices.append(s._impl)  # pylint: disable=protected-access
    return self._impl.load(block_hashes, raw_slices, device_block_ids)

  def poll_save_status(
      self,
  ) -> tuple[list[bytes], list[bytes], list[bytes], list[bytes], list[bytes]]:
    """Polls the status of all active Save operations, local and remote.

    For completed local transfers it advances the LRU block states to
    HOST_AND_HBM and updates their host block locations; for failed ones it
    releases the allocated host blocks. For remote saves it asks each
    destination for a verdict.

    Returns:
      A tuple of (done, failed, pending, existing, unregistered). The last two
      annotate REMOTE failures rather than being outcomes of their own, and
      are empty for local saves:
        done: Hashes whose save completed. For a remote save that means the
          destination now holds AND has published them, including the case
          where it already had them -- hashes are content-addressed, so a peer
          having them is the post-condition the caller wanted. This is the
          only result that makes it safe to drop a local copy.
        failed: Hashes whose save did not succeed.
        pending: Hashes whose save is still in progress. Note this means
          different things on the two paths: for a local save it is bounded by
          a DMA, for a remote one by the destination answering or the ~30s
          HOLD window elapsing.
        existing: Hashes a destination already held when it refused a PARTIAL
          batch. This store does not reissue with the remainder -- doing so is
          the caller's decision, and this is the list it needs to make it.
        unregistered: The destination HAS these -- the transfer succeeded --
          but could not publish them, so no lookup will find them there. They
          are reported failed because the safe default is to keep your own
          copy: freeing it would move the block from findable-here to
          findable-nowhere. A caller that only needed the peer to hold the
          bytes may treat this as success; a caller that was about to free its
          copy must not.

    A hash in `existing` or `unregistered` also appears in `failed`, not
    instead of it.
    """
    return self._impl.poll_save_status()

  def poll_load_status(self) -> tuple[list[bytes], list[bytes], list[bytes]]:
    """Polls the status of all active asynchronous Load operations.

    For completed LOCAL transfers, it advances the LRU block states to
    HOST_AND_HBM and updates their device block locations. A completed REMOTE
    load is only reported here -- it records nothing locally. A completed
    SHARED_STORAGE recall is published into this store's host cache as an
    unpinned HOST_AND_HBM entry.

    Returns:
      A tuple of (done, failed, pending), where:
        done: List of block hashes whose Load transfer successfully completed.
        failed: List of block hashes whose Load transfer failed.
        pending: List of block hashes whose Load transfer is still in progress.
    """
    return self._impl.poll_load_status()

  def set_eviction_callback(
      self, callback: Callable[[list[bytes]], None] | None
  ) -> None:
    """Registers a callback invoked upon host LRU cache eviction.

    Args:
      callback: Function called with the list of evicted block hashes, or None
        to unregister.
    """
    self._impl.set_eviction_callback(callback)

  def read_remote(
      self,
      block_hashes: list[bytes],
      slices: list[RaidenBlockId],
      device_block_ids: list[int],
  ) -> bool:
    """Reads REMOTE and/or SHARED_STORAGE blocks into local HBM.

    Returns as soon as the reads are issued; poll with poll_load_status()
    (poll_remote_read_status() is an alias). Each slice is routed by status:
    REMOTE -> its owning peer (one peer per call), SHARED_STORAGE -> the
    secondary storage tier. Both may be mixed in one call. Local HOST blocks
    go through load(). This is load(slices=...) restricted to non-local
    slices: both reach the same C++ path.

    PIN CONTRACT: none. No pin is required, taken or consumed; do not release()
    these hashes.

    STAGING BEHAVIOR: the store allocates host staging blocks internally. For
    both sources it may evict UNPINNED cached blocks to make room, never
    pinned ones (your lookup() pins for load() are safe); a block evicted this
    way is dropped from this store's host cache, not moved to another tier.
    A read from a peer with no store registered in the global registry fails
    without evicting; a registered but unreachable peer may still evict.
      REMOTE peer    -- the staging blocks are freed on success and on
                        failure.
      SHARED_STORAGE -- on success each block is kept in this store's host
                        cache as an unpinned HOST_AND_HBM entry; on failure
                        the staging blocks are freed.

    SUBSEQUENT LOOKUPS:
      REMOTE peer    -- nothing is recorded locally: lookup() without global
                        still misses, and a global lookup() may report REMOTE
                        again. Your own block manager must remember that it
                        owns the device block.
      SHARED_STORAGE -- a later lookup() is a local HOST_AND_HBM hit (pinned if
                        pin_found), so load it with load() under the local pin
                        contract. The entry is unpinned and may be evicted at
                        any time, after which lookup() reports SHARED_STORAGE
                        again.
      Failure        -- nothing is recorded for either source.

    A peer read needs a global registry to resolve the peer; without one the
    peer hashes are reported failed.

    Args:
      block_hashes: Block hashes to read.
      slices: One REMOTE or SHARED_STORAGE RaidenBlockId per hash; a lookup()
        answer can be passed straight through.
      device_block_ids: One local device block id per hash. Mandatory. On
        FAILURE their contents are UNDEFINED; treat them as scratch until the
        read reports success.

    Returns:
      True if launched; False if validation failed (a slice that is not
      REMOTE or SHARED_STORAGE, two peers, duplicate hash, a REMOTE slice
      naming this store, a hash already loading, or SHARED_STORAGE with no
      secondary backend). A launched read may still fail, including for lack
      of host staging blocks; check the poll.
    """
    # Local slices would take load()'s local path and consume the caller's
    # pins, which this call promises never to do.
    non_local = (BlockStatus.REMOTE, BlockStatus.SHARED_STORAGE)
    if any(s.status not in non_local for s in slices):
      return False
    return self.load(block_hashes, device_block_ids, slices=slices)

  def poll_remote_read_status(
      self,
  ) -> tuple[list[bytes], list[bytes], list[bytes]]:
    """Polls the status of all active remote reads.

    Returns:
      A tuple of (done, failed, pending), where:
        done: List of block hashes whose remote read successfully completed.
        failed: List of block hashes whose remote read failed.
        pending: List of block hashes whose remote read is still in progress.
    """
    return self.poll_load_status()

import TpuSyncVerify.Common.ModelCheck
import TpuSyncVerify.Transfer.Caller.Traces

/-!
# Intra-worker NUMA sub-manager barrier (`TpuSyncVerify.Transfer.Caller.NumaBarrier`)

Where `MultiWorker.lean` models `KVOutputAggregator` combining completions across
worker processes above `get_transfer_results()`, this module models the barrier
*inside* one JAX worker (`NumaAwareKVCacheManager::CompleteReadRaw` in
`tpu_sync/frameworks/jax/kv_cache_manager.cc`), which aggregates
`(done_sending, done_recving, failed_recving)` across `sub_managers_` before
`TPUConnectorWorker.get_transfer_results` forwards the worker's report to vLLM,
across arbitrarily many sequential transfers reusing `req_id` (`recycle`).

## Policies (`NumaPolicy`)

1. **`NumaPolicy.settledCounts`** (shipping `CompleteReadRaw`): each sub-manager
   terminal report increments `done_sending_counts_[req]`,
   `done_recving_counts_[req]`, or `failed_recving_counts_[req]` and runs
   `process_completion(req)`. Once `s_count + r_count + f_count >= expected`
   (`req_expected_counts_[req]` when set by `StartRead(remote_descriptors)`,
   else `num_subs`), it emits `failed_recving` if `f_count > 0`, else
   `done_recving` at `r_count >= expected`, else `done_sending` at
   `s_count >= expected` (else `failed_recving`), and erases all four per-request
   map entries.
2. **`NumaPolicy.eagerFailSet`** (mutant): replaces `failed_recving_counts_`
   with a per-request failure set (`NumaMgr.failedRecvingSet`):
   * `done_sending_counts_[req]` emits `done_sending` and erases its entry at
     `num_subs`;
   * `done_recving_counts_[req]` emits `done_recving` (unless `req` is in the
     failure set) and erases `done_recving_counts_[req]`,
     `req_expected_counts_[req]`, and the set entry at `expected`;
   * the first failing sub-manager's `insert(req).second` emits `failed_recving`
     immediately, without waiting for sibling sub-managers or erasing any entry.

## Main results

* **Safety (`numa_settledCounts_safe`).** Across unbounded `recycle` rounds, for
  any independent `numSubsP ≥ 1` and `numSubsD ≥ 1`, both failure policies, both
  `StartRead` overloads (`setExpected`), and any `Contract`-satisfying
  connector: HBM is never freed while a sub-manager is still unpublished
  (`numaEarlyFree = false`, discharging `Pipeline` **A4** across sub-managers),
  no blocks leak on P or D (`numaLeakP = false`, `numaLeakD = false`), and D
  never decodes unwritten KV (`numaDecodesUnwritten = false`).
* **Map cleanup & `expected` equivalence (`numa_settledCounts_maps_clean`,
  `numaProcessSettled_expected_numSubs_eq_none`).** Every settled round erases
  all four per-request map entries so `recycle` returns to `numaInit` (closing
  the exhaustive `numaSearch` checks with `.safe`), and pre-setting
  `req_expected_counts_[req] = num_subs` (`StartRead(remote_descriptors)`) is
  equivalent to leaving it unset (`StartRead(remote_endpoint)`).
* **Test replay & mutant counterexamples (`trace_settledCounts_*`,
  `trace_eagerFailSet_*`).** Replays the seven `KVCacheManagerWrapperTest`
  barrier/consensus tests (`setExpected = false`),
  `StartReadUnifiedMultiEndpointMultiSubManager` (`setExpected = true`), and a
  3-sub-manager mixed-outcome trace (`trace_settledCounts_three_subs_mixed_outcome`)
  on `settledCounts`, and refutes `eagerFailSet` on both coupled failure modes:
  early HBM free while a sibling sub-manager's DMA is still in flight
  (`trace_eagerFailSet_recv_early_free`, `trace_eagerFailSet_send_early_free`)
  and stale map state across `req_id` reuse
  (`trace_eagerFailSet_single_sub_reuse_leaks`,
  `trace_eagerFailSet_partial_fail_desync_premature_doneRecving`).

## Assumptions

* **N1 (one report per participating sub-manager per round).** Each of the
  `num_subs` sub-managers reaches its `mu_` scope and publishes one terminal
  outcome per transfer (`pSub` / `dSub` fire once per round; `Caller` **B1** per
  sub-manager). Once inside `KVCacheManagerWithTransfer`'s `mu_` scope that holds
  (duplicate UUIDs, creation/registration failures, and settled sessions each
  report once; same-`req_id` re-delivery is a no-op). Not modelled are pre-`mu_`
  returns with no report (`StartReadInputVectorValidation`, empty `block_ids` in
  `NotifyForRead`) and mid-loop exceptions (`CheckHostBlockIds`,
  `FaultInjectThrow`) that leave only a subset of sub-managers registered (and
  `req_expected_counts_[req_id]` already set on the descriptors overload), which
  stall the barrier short of `expected` and leave counts behind.
* **N2 (positive sub-manager counts, independent on P and D).**
  `NumaAwareKVCacheManager::InitSubManagers` creates one sub-manager unless
  `ENABLE_MULTI_NUMA` is `1` or `true`, in which case it creates one per device
  NUMA node (`GetPjRtDeviceNumaNode`), or `min(num_ext_nics, total_num_shards_)`
  round-robin sub-managers when multiple shards share one node on a multi-NIC
  host; `CompleteReadRaw` returns early when `num_subs == 0`.
  `numa_settledCounts_safe` and `numa_settledCounts_maps_clean` quantify over
  all independent `numSubsP ≥ 1` and `numSubsD ≥ 1`.
* **N3 (`req_id` reuse only after the previous transfer is released).**
  `recycle` fires only once every sub-manager has settled and both schedulers
  have freed the blocks (implied by `pHeld = false ∧ dHeld = false` under
  `settledCounts`; a lower bound under `eagerFailSet`). vLLM randomizes request
  ids unless `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1` (turning `eagerFailSet`'s
  uncleaned entries into unbounded map growth rather than `req_id` collision),
  whereas direct `jax::KVCacheManager` callers may reuse deterministic ids.
* **N4 (one sub-manager report per step, serialized by the GIL).** Splitting one
  `CompleteReadRaw()` batch into consecutive `pSub` / `dSub` steps only adds
  interleavings (sound for safety), and the `nanobind` bindings
  (`notify_for_read`, `start_read`, `complete_read` in
  `tpu_raiden_jax_module.cc`) hold the GIL so the unguarded count maps are never
  accessed concurrently.
-/

namespace TpuSyncVerify.Transfer.Caller

/-- Which of the three `CompleteReadRaw()` vectors (`done_sending`,
`done_recving`, `failed_recving`) a `NumaAwareKVCacheManager` step emits for one
request. -/
inductive RawReport where
  | doneSending
  | doneRecving
  | failedRecving
  deriving Repr, DecidableEq

/-- Sub-manager aggregation policy in `NumaAwareKVCacheManager::CompleteReadRaw`. -/
inductive NumaPolicy where
  /-- Mutant: eager `failed_recving` through a per-request failure set, cleared
  only when `done_recving_counts_` reaches `expected`. -/
  | eagerFailSet
  /-- `process_completion` in `kv_cache_manager.cc`: `failed_recving_counts_`
  with emission and full map cleanup at
  `s_count + r_count + f_count >= expected`. -/
  | settledCounts
  deriving Repr, DecidableEq

/-- Persistent per-`req_id` map state held inside one `NumaAwareKVCacheManager`
across `CompleteReadRaw()` polls and across transfers that reuse `req_id`. -/
structure NumaMgr where
  /-- `done_sending_counts_[req]` (`0` when absent). -/
  doneSendingCounts : Nat := 0
  /-- `done_recving_counts_[req]` (`0` when absent). -/
  doneRecvingCounts : Nat := 0
  /-- `failed_recving_counts_[req]` (`0` when absent; used by `settledCounts`). -/
  failedRecvingCounts : Nat := 0
  /-- Membership in the `eagerFailSet` mutant's per-request failure set (no C++
  field). -/
  failedRecvingSet : Bool := false
  /-- `req_expected_counts_[req]` (`none` when absent; set to `some numSubs` by
  `NumaAwareKVCacheManager::StartRead(remote_descriptors)`). -/
  reqExpected : Option Nat := none
  deriving Repr, DecidableEq

/-- `process_completion` in `NumaAwareKVCacheManager::CompleteReadRaw`: once
`s_count + r_count + f_count >= expected`, emit `failed_recving` if
`f_count > 0`, else `done_recving` at `r_count >= expected`, else `done_sending`
at `s_count >= expected`, else `failed_recving`; and erase all four map entries
for `req`. -/
def numaProcessSettled (numSubs : Nat) (m : NumaMgr) :
    NumaMgr × Option RawReport :=
  let expected := m.reqExpected.getD numSubs
  let total := m.doneSendingCounts + m.doneRecvingCounts + m.failedRecvingCounts
  if total ≥ expected then
    let out :=
      if m.failedRecvingCounts > 0 then RawReport.failedRecving
      else if m.doneRecvingCounts ≥ expected then RawReport.doneRecving
      else if m.doneSendingCounts ≥ expected then RawReport.doneSending
      else RawReport.failedRecving
    ({}, some out)
  else
    (m, none)

/-- Pre-setting `req_expected_counts_[req] = numSubs` in
`StartRead(remote_descriptors)` produces the exact same emitted report as leaving
`req_expected_counts_` unset (`none`), and resets to `{}` on emission. -/
theorem numaProcessSettled_expected_numSubs_eq_none (numSubs : Nat) (m : NumaMgr) :
    numaProcessSettled numSubs { m with reqExpected := some numSubs } =
      let (m', out) := numaProcessSettled numSubs { m with reqExpected := none }
      (if out.isSome then m' else { m' with reqExpected := some numSubs }, out) := by
  simp only [numaProcessSettled, Option.getD_some, Option.getD_none]
  split <;> simp

/-- One producer sub-manager report in `NumaAwareKVCacheManager::CompleteReadRaw`:
`ok = true` lands in `s` (`done_sending`), `ok = false` lands in `f`
(`failed_recving`, since `KVCacheManagerWithTransfer::CompleteReadWithDetails`
places failed or timed-out sends in `failed_recving_`). -/
def numaStepSend (pol : NumaPolicy) (numSubs : Nat) (ok : Bool) (m : NumaMgr) :
    NumaMgr × Option RawReport :=
  match pol with
  | .eagerFailSet =>
    if ok then
      let cnt := m.doneSendingCounts + 1
      if cnt = numSubs then
        ({ m with doneSendingCounts := 0 }, some .doneSending)
      else
        ({ m with doneSendingCounts := cnt }, none)
    else
      if !m.failedRecvingSet then
        ({ m with failedRecvingSet := true }, some .failedRecving)
      else
        (m, none)
  | .settledCounts =>
    if ok then
      numaProcessSettled numSubs { m with doneSendingCounts := m.doneSendingCounts + 1 }
    else
      numaProcessSettled numSubs { m with failedRecvingCounts := m.failedRecvingCounts + 1 }

/-- One consumer sub-manager report in `NumaAwareKVCacheManager::CompleteReadRaw`:
`ok = true` lands in `r` (`done_recving`), `ok = false` lands in `f`
(`failed_recving`). -/
def numaStepRecv (pol : NumaPolicy) (numSubs : Nat) (ok : Bool) (m : NumaMgr) :
    NumaMgr × Option RawReport :=
  match pol with
  | .eagerFailSet =>
    if ok then
      let cnt := m.doneRecvingCounts + 1
      let expected := m.reqExpected.getD numSubs
      if cnt ≥ expected then
        let emit := if !m.failedRecvingSet then some RawReport.doneRecving else none
        ({ m with doneRecvingCounts := 0, reqExpected := none, failedRecvingSet := false }, emit)
      else
        ({ m with doneRecvingCounts := cnt }, none)
    else
      if !m.failedRecvingSet then
        ({ m with failedRecvingSet := true }, some .failedRecving)
      else
        (m, none)
  | .settledCounts =>
    if ok then
      numaProcessSettled numSubs { m with doneRecvingCounts := m.doneRecvingCounts + 1 }
    else
      numaProcessSettled numSubs { m with failedRecvingCounts := m.failedRecvingCounts + 1 }

/-- Producer connector mapping from `CompleteReadRaw()` output for `req`. -/
def rawToSendSignal (conn : Connector) : Option RawReport → Signal
  | some .doneSending => conn.onSend true
  | some .failedRecving => conn.onSend false
  | _ => {}

/-- Consumer connector mapping from `CompleteReadRaw()` output for `req`. -/
def rawToRecvSignal (conn : Connector) : Option RawReport → Signal
  | some .doneRecving => conn.onRecv true
  | some .failedRecving => conn.onRecv false
  | _ => {}

/-- Configuration of the single-worker NUMA barrier + connector + scheduler model. -/
structure NumaCfg where
  conn : Connector
  policy : Policy
  numaPolicy : NumaPolicy := .settledCounts
  /-- Number of producer sub-managers (`≥ 1`). -/
  numSubsP : Nat := 2
  /-- Number of consumer sub-managers (`≥ 1`). -/
  numSubsD : Nat := 2
  /-- `true` models `StartRead(remote_descriptors)` setting
  `req_expected_counts_[req_id] = sub_managers_.size()`; `false` models
  `StartRead(remote_endpoint)` leaving `req_expected_counts_` unset. -/
  setExpected : Bool := true

/-- State of one `req_id` across P's and D's `NumaAwareKVCacheManager`s, their
per-sub-manager session publications for the active round, and the engine
schedulers. -/
structure NumaS where
  /-- Producer sub-manager publications in the current round (length `numSubsP`). -/
  sendSubs : List (Option Bool) := []
  /-- Consumer sub-manager publications in the current round (length `numSubsD`). -/
  recvSubs : List (Option Bool) := []
  /-- Producer `NumaAwareKVCacheManager` persistent map state for `req_id`. -/
  pMgr : NumaMgr := {}
  /-- Consumer `NumaAwareKVCacheManager` persistent map state for `req_id`. -/
  dMgr : NumaMgr := {}
  /-- P still holds the request's KV blocks. -/
  pHeld : Bool := true
  dStatus : DStatus := .waitingRemoteKv
  /-- D still holds the blocks allocated for the remote KV. -/
  dHeld : Bool := true
  /-- `request_id ∈ finished_recving_kv_req_ids` (`Scheduler`). -/
  dFinRecv : Bool := false
  /-- `request_id ∈ failed_recving_kv_req_ids` (`Scheduler`). -/
  dFailRecv : Bool := false
  deriving Repr, DecidableEq

def numaInitDExpected (c : NumaCfg) : Option Nat :=
  if c.setExpected then some c.numSubsD else none

def numaInit (c : NumaCfg) : NumaS :=
  { sendSubs := List.replicate c.numSubsP none
    recvSubs := List.replicate c.numSubsD none
    dMgr := { reqExpected := numaInitDExpected c } }

inductive NumaEv where
  /-- Producer sub-manager `sub` (`0 ≤ sub < numSubsP`) settles with `ok`,
  polled by `NumaAwareKVCacheManager::CompleteReadRaw` on P. -/
  | pSub (sub : Nat) (ok : Bool)
  /-- Consumer sub-manager `sub` (`0 ≤ sub < numSubsD`) settles with `ok`,
  polled by `NumaAwareKVCacheManager::CompleteReadRaw` on D. -/
  | dSub (sub : Nat) (ok : Bool)
  /-- D's next `Scheduler.schedule` promotes the waiting request. -/
  | promote
  /-- D's request leaves the engine (`Scheduler.finish_requests`). -/
  | finish
  /-- Once all participating sub-managers on P and D have settled and both
  schedulers have released the transfer's HBM, a new transfer reuses the same
  `req_id`, preserving `pMgr` and `dMgr` (with `StartRead` updating
  `dMgr.reqExpected` when `setExpected = true`). -/
  | recycle
  deriving Repr, DecidableEq

/-! ## Sub-manager list counting and aggregate helpers -/

def countSome : List (Option Bool) → Nat
  | [] => 0
  | none :: xs => countSome xs
  | some _ :: xs => countSome xs + 1

def countOk : List (Option Bool) → Nat
  | [] => 0
  | some true :: xs => countOk xs + 1
  | _ :: xs => countOk xs

def countFail : List (Option Bool) → Nat
  | [] => 0
  | some false :: xs => countFail xs + 1
  | _ :: xs => countFail xs

def allSubsDone (xs : List (Option Bool)) : Bool := xs.all Option.isSome

def allSubsOk (xs : List (Option Bool)) : Bool := xs.all (· == some true)

def allPSubsDone (s : NumaS) : Bool := allSubsDone s.sendSubs

def allDSubsDone (s : NumaS) : Bool := allSubsDone s.recvSubs

def allPSubsOk (s : NumaS) : Bool := allSubsOk s.sendSubs

def allDSubsOk (s : NumaS) : Bool := allSubsOk s.recvSubs

/-- Projection onto the single-worker `Caller.S` scheduler state, with aggregate
publication defined once every participating sub-manager has settled. -/
def numaToS (s : NumaS) : S where
  sendPub := if allPSubsDone s then some (allPSubsOk s) else none
  recvPub := if allDSubsDone s then some (allDSubsOk s) else none
  pHeld := s.pHeld
  dStatus := s.dStatus
  dHeld := s.dHeld
  dFinRecv := s.dFinRecv
  dFailRecv := s.dFailRecv

def numaWithS (s : NumaS) (base : S) : NumaS :=
  { s with pHeld := base.pHeld, dStatus := base.dStatus, dHeld := base.dHeld,
           dFinRecv := base.dFinRecv, dFailRecv := base.dFailRecv }

def numaPSub (c : NumaCfg) (sub : Nat) (ok : Bool) (s : NumaS) : Option NumaS :=
  match s.sendSubs[sub]? with
  | some none =>
    let (pMgr', rep) := numaStepSend c.numaPolicy c.numSubsP ok s.pMgr
    let sig := rawToSendSignal c.conn rep
    let base' := applySend sig (numaToS s)
    let s' := { s with sendSubs := s.sendSubs.set sub (some ok), pMgr := pMgr' }
    some (numaWithS s' base')
  | _ => none

def numaDSub (c : NumaCfg) (sub : Nat) (ok : Bool) (s : NumaS) : Option NumaS :=
  match s.recvSubs[sub]? with
  | some none =>
    let (dMgr', rep) := numaStepRecv c.numaPolicy c.numSubsD ok s.dMgr
    let sig := rawToRecvSignal c.conn rep
    let base' := applyRecv c.policy sig (numaToS s)
    let s' := { s with recvSubs := s.recvSubs.set sub (some ok), dMgr := dMgr' }
    some (numaWithS s' base')
  | _ => none

def numaPromote (s : NumaS) : Option NumaS :=
  (promote (numaToS s)).map (numaWithS s)

def numaFinish (s : NumaS) : Option NumaS :=
  (finish (numaToS s)).map (numaWithS s)

def numaRecycle (c : NumaCfg) (s : NumaS) : Option NumaS :=
  if allPSubsDone s && allDSubsDone s && !s.pHeld && !s.dHeld then
    let dMgr' := if c.setExpected then
                   { s.dMgr with reqExpected := some c.numSubsD }
                 else s.dMgr
    some { sendSubs := List.replicate c.numSubsP none
           recvSubs := List.replicate c.numSubsD none
           pMgr := s.pMgr, dMgr := dMgr'
           pHeld := true, dStatus := .waitingRemoteKv, dHeld := true
           dFinRecv := false, dFailRecv := false }
  else none

def numaStep (c : NumaCfg) (s : NumaS) : NumaEv → Option NumaS
  | .pSub sub ok => numaPSub c sub ok s
  | .dSub sub ok => numaDSub c sub ok s
  | .promote => numaPromote s
  | .finish => numaFinish s
  | .recycle => numaRecycle c s

def numaSys (c : NumaCfg) : System NumaS NumaEv := ⟨numaInit c, numaStep c⟩

/-! ## Properties -/

/-- P frees its HBM while a participating P sub-manager is still unpublished
(D2H still in flight), or D frees its HBM while a participating D sub-manager is
still unpublished (H2D still in flight). -/
def numaEarlyFree (s : NumaS) : Bool :=
  (!allPSubsDone s && !s.pHeld) || (!allDSubsDone s && !s.dHeld)

/-- All participating P sub-managers have settled and P still holds the blocks. -/
def numaLeakP (s : NumaS) : Bool :=
  leakP (numaToS s)

/-- All participating D sub-managers have settled and D either keeps the request
parked with no completion signal or has finished it with the free deferred. -/
def numaLeakD (s : NumaS) : Bool :=
  leakD (numaToS s)

/-- D decodes while not every participating D sub-manager succeeded in the
current round. -/
def numaDecodesUnwritten (s : NumaS) : Bool :=
  decodesUnwritten (numaToS s)

def numaViolates (s : NumaS) : Bool :=
  numaEarlyFree s || numaLeakP s || numaLeakD s || numaDecodesUnwritten s

def NumaSafe (s : NumaS) : Prop :=
  numaViolates s = false

/-! ## List-counting and generic `settledCounts` step lemmas -/

theorem countSome_eq_add : ∀ xs : List (Option Bool), countSome xs = countOk xs + countFail xs
  | [] => rfl
  | none :: xs => by simp [countSome, countOk, countFail, countSome_eq_add xs]
  | some true :: xs => by simp [countSome, countOk, countFail, countSome_eq_add xs]; omega
  | some false :: xs => by simp [countSome, countOk, countFail, countSome_eq_add xs]; omega

theorem countSome_le_length : ∀ xs : List (Option Bool), countSome xs ≤ xs.length
  | [] => Nat.le_refl 0
  | none :: xs => by
    have ih := countSome_le_length xs
    simp [countSome]; omega
  | some _ :: xs => by
    have ih := countSome_le_length xs
    simp [countSome]; omega

theorem countOk_replicate_none : ∀ n, countOk (List.replicate n none) = 0
  | 0 => rfl
  | n + 1 => by simp [List.replicate_succ, countOk, countOk_replicate_none n]

theorem countFail_replicate_none : ∀ n, countFail (List.replicate n none) = 0
  | 0 => rfl
  | n + 1 => by simp [List.replicate_succ, countFail, countFail_replicate_none n]

theorem countSome_replicate_none (n : Nat) : countSome (List.replicate n none) = 0 := by
  rw [countSome_eq_add, countOk_replicate_none, countFail_replicate_none]

theorem allSubsDone_iff_countSome : ∀ xs : List (Option Bool),
    allSubsDone xs = true ↔ countSome xs = xs.length
  | [] => by simp [allSubsDone, countSome]
  | none :: xs => by
    have hle := countSome_le_length xs
    simp [allSubsDone, countSome]; omega
  | some _ :: xs => by
    have ih := allSubsDone_iff_countSome xs
    simp [allSubsDone, countSome] at ih ⊢; exact ih

theorem allSubsDone_eq_false_iff_lt (xs : List (Option Bool)) :
    allSubsDone xs = false ↔ countSome xs < xs.length := by
  have hle := countSome_le_length xs
  have hiff := allSubsDone_iff_countSome xs
  cases hd : allSubsDone xs <;> simp_all <;> omega

theorem allSubsOk_iff_countOk : ∀ xs : List (Option Bool),
    allSubsOk xs = true ↔ countOk xs = xs.length
  | [] => by simp [allSubsOk, countOk]
  | none :: xs => by
    have hle := countSome_le_length xs
    have hadd := countSome_eq_add xs
    simp [allSubsOk, countOk]; omega
  | some false :: xs => by
    have hle := countSome_le_length xs
    have hadd := countSome_eq_add xs
    simp [allSubsOk, countOk]; omega
  | some true :: xs => by
    have ih := allSubsOk_iff_countOk xs
    simp [allSubsOk, countOk] at ih ⊢; exact ih

theorem allSubsOk_of_done_iff (xs : List (Option Bool)) (hd : countSome xs = xs.length) :
    allSubsOk xs = true ↔ countFail xs = 0 := by
  have hadd := countSome_eq_add xs
  rw [allSubsOk_iff_countOk]; omega

theorem allSubsOk_of_done_eq (xs : List (Option Bool)) (hd : allSubsDone xs = true) :
    allSubsOk xs = (countFail xs == 0) := by
  have hcnt := (allSubsDone_iff_countSome xs).mp hd
  have hiff := allSubsOk_of_done_iff xs hcnt
  cases ho : allSubsOk xs <;> cases hf : (countFail xs == 0) <;> simp_all

theorem countSome_lt_of_getElem?_none : ∀ {xs : List (Option Bool)} {i : Nat},
    xs[i]? = some none → countSome xs < xs.length
  | [], _, h => by simp at h
  | none :: xs, 0, _ => by
    have := countSome_le_length xs
    simp [countSome]; omega
  | some _ :: xs, 0, h => by simp at h
  | none :: xs, i + 1, h => by
    have ih := countSome_lt_of_getElem?_none (by simpa using h)
    simp [countSome]; omega
  | some _ :: xs, i + 1, h => by
    have ih := countSome_lt_of_getElem?_none (by simpa using h)
    simp [countSome]; omega

theorem countOk_set_none : ∀ {xs : List (Option Bool)} {i : Nat} (ok : Bool),
    xs[i]? = some none → countOk (xs.set i (some ok)) = countOk xs + if ok then 1 else 0
  | [], _, _, h => by simp at h
  | none :: xs, 0, true, _ => by simp [countOk]
  | none :: xs, 0, false, _ => by simp [countOk]
  | some _ :: xs, 0, _, h => by simp at h
  | x :: xs, i + 1, ok, h => by
    have ih := countOk_set_none ok (by simpa using h)
    cases x with
    | none => simp [countOk, ih]
    | some b => cases b <;> simp [countOk, ih] <;> omega

theorem countFail_set_none : ∀ {xs : List (Option Bool)} {i : Nat} (ok : Bool),
    xs[i]? = some none → countFail (xs.set i (some ok)) = countFail xs + if ok then 0 else 1
  | [], _, _, h => by simp at h
  | none :: xs, 0, true, _ => by simp [countFail]
  | none :: xs, 0, false, _ => by simp [countFail]
  | some _ :: xs, 0, _, h => by simp at h
  | x :: xs, i + 1, ok, h => by
    have ih := countFail_set_none ok (by simpa using h)
    cases x with
    | none => simp [countFail, ih]
    | some b => cases b <;> simp [countFail, ih] <;> omega

theorem countSome_set_none {xs : List (Option Bool)} {i : Nat} (ok : Bool)
    (h : xs[i]? = some none) : countSome (xs.set i (some ok)) = countSome xs + 1 := by
  rw [countSome_eq_add, countOk_set_none ok h, countFail_set_none ok h, countSome_eq_add]
  cases ok <;> simp <;> omega

private theorem stepSend_stutter {n okCnt failCnt : Nat} {ok : Bool}
    (hlt : okCnt + failCnt + 1 < n) :
    numaStepSend .settledCounts n ok { doneSendingCounts := okCnt, failedRecvingCounts := failCnt } =
      ({ doneSendingCounts := okCnt + if ok then 1 else 0,
         failedRecvingCounts := failCnt + if ok then 0 else 1 }, none) := by
  cases ok <;> simp [numaStepSend, numaProcessSettled] <;> omega

private theorem stepSend_settle {n okCnt failCnt : Nat} {ok : Bool}
    (hn : 0 < n) (heq : okCnt + failCnt + 1 = n) :
    numaStepSend .settledCounts n ok { doneSendingCounts := okCnt, failedRecvingCounts := failCnt } =
      ({}, some (if (failCnt + if ok then 0 else 1) = 0 then .doneSending else .failedRecving)) := by
  cases ok
  · simp [numaStepSend, numaProcessSettled, show n ≤ okCnt + (failCnt + 1) by omega]
  · simp [numaStepSend, numaProcessSettled, show n ≤ okCnt + 1 + failCnt by omega]
    by_cases hf : failCnt = 0
    · simp [hf, show n ≤ okCnt + 1 by omega, show n ≠ 0 by omega]
    · simp [hf, show 0 < failCnt by omega]

private theorem stepRecv_stutter {n okCnt failCnt : Nat} {setExp ok : Bool}
    (hlt : okCnt + failCnt + 1 < n) :
    numaStepRecv .settledCounts n ok
        { doneRecvingCounts := okCnt, failedRecvingCounts := failCnt,
          reqExpected := if setExp then some n else none } =
      ({ doneRecvingCounts := okCnt + if ok then 1 else 0,
         failedRecvingCounts := failCnt + if ok then 0 else 1,
         reqExpected := if setExp then some n else none }, none) := by
  cases setExp <;> cases ok <;> simp [numaStepRecv, numaProcessSettled] <;> omega

private theorem stepRecv_settle {n okCnt failCnt : Nat} {setExp ok : Bool}
    (heq : okCnt + failCnt + 1 = n) :
    numaStepRecv .settledCounts n ok
        { doneRecvingCounts := okCnt, failedRecvingCounts := failCnt,
          reqExpected := if setExp then some n else none } =
      ({}, some (if (failCnt + if ok then 0 else 1) = 0 then .doneRecving else .failedRecving)) := by
  cases setExp <;> cases ok
  · simp [numaStepRecv, numaProcessSettled, show n ≤ okCnt + (failCnt + 1) by omega]
  · simp [numaStepRecv, numaProcessSettled, show n ≤ okCnt + 1 + failCnt by omega]
    by_cases hf : failCnt = 0
    · simp [hf, show n ≤ okCnt + 1 by omega]
    · simp [hf, show 0 < failCnt by omega]
  · simp [numaStepRecv, numaProcessSettled, show n ≤ okCnt + (failCnt + 1) by omega]
  · simp [numaStepRecv, numaProcessSettled, show n ≤ okCnt + 1 + failCnt by omega]
    by_cases hf : failCnt = 0
    · simp [hf, show n ≤ okCnt + 1 by omega]
    · simp [hf, show 0 < failCnt by omega]

private theorem rawSend_settled (conn : Connector) (resOk : Bool) :
    rawToSendSignal conn (some (if resOk then .doneSending else .failedRecving)) =
      conn.onSend resOk := by
  cases resOk <;> rfl

private theorem rawRecv_settled (conn : Connector) (resOk : Bool) :
    rawToRecvSignal conn (some (if resOk then .doneRecving else .failedRecving)) =
      conn.onRecv resOk := by
  cases resOk <;> rfl

/-! ## Invariant and safety proof for `NumaPolicy.settledCounts` -/

/-- Inductive invariant for `NumaPolicy.settledCounts` under any connector
meeting `Contract` and any independent `numSubsP ≥ 1`, `numSubsD ≥ 1`:
1. Single-worker `Caller.Inv` holds on `numaToS s` (stuttering refinement onto
   `Caller.sys`);
2. `sendSubs.length = c.numSubsP` and `recvSubs.length = c.numSubsD`;
3. `pHeld = true` before `allPSubsDone` and `dHeld = true` before `allDSubsDone`;
4. Before `allPSubsDone` (resp. `allDSubsDone`), `pMgr` (resp. `dMgr`) holds the
   exact count of `ok` and `fail` sub-managers in the current round; once all
   participating sub-managers settle, `pMgr = {}` (resp. `dMgr = {}`). -/
structure NumaInv (c : NumaCfg) (s : NumaS) : Prop where
  caller : Inv (numaToS s)
  p_len : s.sendSubs.length = c.numSubsP
  d_len : s.recvSubs.length = c.numSubsD
  p_held : allPSubsDone s = false → s.pHeld = true
  d_held : allDSubsDone s = false → s.dHeld = true
  p_mgr_active : allPSubsDone s = false →
    s.pMgr = { doneSendingCounts := countOk s.sendSubs,
               failedRecvingCounts := countFail s.sendSubs }
  p_mgr_done : allPSubsDone s = true → s.pMgr = {}
  d_mgr_active : allDSubsDone s = false →
    s.dMgr = { doneRecvingCounts := countOk s.recvSubs,
               failedRecvingCounts := countFail s.recvSubs,
               reqExpected := numaInitDExpected c }
  d_mgr_done : allDSubsDone s = true → s.dMgr = {}

theorem numaInv_init {c : NumaCfg} (hP : 0 < c.numSubsP) (hD : 0 < c.numSubsD) :
    NumaInv c (numaInit c) := by
  have hp0 : allPSubsDone (numaInit c) = false := by
    unfold allPSubsDone
    rw [allSubsDone_eq_false_iff_lt]
    simp [numaInit, countSome_replicate_none, hP]
  have hd0 : allDSubsDone (numaInit c) = false := by
    unfold allDSubsDone
    rw [allSubsDone_eq_false_iff_lt]
    simp [numaInit, countSome_replicate_none, hD]
  refine {
    caller := by
      have h0 : numaToS (numaInit c) = init := by
        simp [numaToS, hp0, hd0]
        rfl
      rw [h0]
      exact inv_init
    p_len := by simp [numaInit]
    d_len := by simp [numaInit]
    p_held := by intro _; rfl
    d_held := by intro _; rfl
    p_mgr_active := by
      intro _
      simp [numaInit, countOk_replicate_none, countFail_replicate_none]
    p_mgr_done := by rw [hp0]; intro hc; cases hc
    d_mgr_active := by
      intro _
      simp [numaInit, countOk_replicate_none, countFail_replicate_none]
    d_mgr_done := by rw [hd0]; intro hc; cases hc }

theorem numaInv_safe {c : NumaCfg} {s : NumaS} (h : NumaInv c s) :
    NumaSafe s := by
  have hcs : Safe (numaToS s) := inv_safe h.caller
  simp only [Safe, violates, Bool.or_eq_false_iff] at hcs
  obtain ⟨⟨hlp, hld⟩, hdu⟩ := hcs
  simp only [NumaSafe, numaViolates, numaLeakP, numaLeakD, numaDecodesUnwritten,
    hlp, hld, hdu, Bool.or_false]
  simp only [numaEarlyFree, Bool.or_eq_false_iff, Bool.and_eq_false_iff,
    Bool.not_eq_false']
  refine ⟨?_, ?_⟩
  · cases hp : allPSubsDone s
    · right; exact h.p_held hp
    · left; rfl
  · cases hd : allDSubsDone s
    · right; exact h.d_held hd
    · left; rfl

private theorem numaToS_withS (s : NumaS) (b : S) :
    numaToS (numaWithS s b) =
      { b with sendPub := (numaToS s).sendPub,
               recvPub := (numaToS s).recvPub } := rfl

private theorem applySend_with_sendPub (sig : Signal) (a : S) (v : Option Bool) :
    applySend sig { a with sendPub := v } = { applySend sig a with sendPub := v } := by
  unfold applySend
  split <;> rfl

private theorem applyRecv_with_recvPub (pol : Policy) (sig : Signal) (a : S) (v : Option Bool) :
    applyRecv pol sig { a with recvPub := v } = { applyRecv pol sig a with recvPub := v } := by
  rcases a with ⟨_, _, _, ds, _, _, _⟩
  rcases sig with ⟨_, fr, le⟩
  cases pol <;> cases le <;> cases fr <;> cases ds <;> rfl

private theorem applySend_d (sig : Signal) (s : S) :
    (applySend sig s).dStatus = s.dStatus ∧
    (applySend sig s).dHeld = s.dHeld ∧
    (applySend sig s).dFinRecv = s.dFinRecv ∧
    (applySend sig s).dFailRecv = s.dFailRecv ∧
    (applySend sig s).recvPub = s.recvPub := by
  unfold applySend
  split <;> simp

private theorem numaInv_pStutter_helper {c : NumaCfg} {s sMid : NumaS}
    (h : NumaInv c s)
    (hlenP : sMid.sendSubs.length = c.numSubsP)
    (hap0 : allPSubsDone s = false)
    (hap1 : allPSubsDone sMid = false)
    (hr : sMid.recvSubs = s.recvSubs)
    (hdm : sMid.dMgr = s.dMgr)
    (hpm : sMid.pMgr = { doneSendingCounts := countOk sMid.sendSubs,
                         failedRecvingCounts := countFail sMid.sendSubs })
    (hfields : sMid.pHeld = s.pHeld ∧ sMid.dStatus = s.dStatus ∧
               sMid.dHeld = s.dHeld ∧ sMid.dFinRecv = s.dFinRecv ∧
               sMid.dFailRecv = s.dFailRecv) :
    NumaInv c sMid := by
  have had_eq : allDSubsDone sMid = allDSubsDone s := by simp [allDSubsDone, hr]
  have haok_d : allDSubsOk sMid = allDSubsOk s := by simp [allDSubsOk, hr]
  have htoS : numaToS sMid = numaToS s := by
    rcases hfields with ⟨h1, h2, h3, h4, h5⟩
    simp [numaToS, hap0, hap1, had_eq, haok_d, h1, h2, h3, h4, h5]
  refine {
    caller := by rw [htoS]; exact h.caller
    p_len := hlenP
    d_len := by rw [hr]; exact h.d_len
    p_held := by intro _; rw [hfields.1]; exact h.p_held hap0
    d_held := by intro hd; rw [hfields.2.2.1]; exact h.d_held (by rwa [← had_eq])
    p_mgr_active := by intro _; exact hpm
    p_mgr_done := by rw [hap1]; intro hc; cases hc
    d_mgr_active := by
      intro hd
      have hd0 : allDSubsDone s = false := by rwa [← had_eq]
      simpa [hdm, hr] using h.d_mgr_active hd0
    d_mgr_done := by
      intro hd
      have hd0 : allDSubsDone s = true := by rwa [← had_eq]
      simpa [hdm] using h.d_mgr_done hd0 }

private theorem numaInv_pSettled_helper {c : NumaCfg} (hc : Contract c.conn)
    {s sMid : NumaS} {resOk : Bool}
    (h : NumaInv c s)
    (hlenP : sMid.sendSubs.length = c.numSubsP)
    (hap0 : allPSubsDone s = false)
    (hap1 : allPSubsDone sMid = true)
    (haok : allPSubsOk sMid = resOk)
    (hr : sMid.recvSubs = s.recvSubs)
    (hdm : sMid.dMgr = s.dMgr)
    (hpm : sMid.pMgr = {}) :
    NumaInv c (numaWithS sMid (applySend (c.conn.onSend resOk) (numaToS s))) := by
  have had_eq : allDSubsDone sMid = allDSubsDone s := by simp [allDSubsDone, hr]
  have haok_d : allDSubsOk sMid = allDSubsOk s := by simp [allDSubsOk, hr]
  have hstep : pOutcome ⟨c.conn, c.policy⟩ resOk (numaToS s) =
      some (numaToS (numaWithS sMid (applySend (c.conn.onSend resOk) (numaToS s)))) := by
    have hnone : (numaToS s).sendPub = none := by simp [numaToS, hap0]
    have hsp_mid : (numaToS sMid).sendPub = some resOk := by simp [numaToS, hap1, haok]
    have hrp_mid : (numaToS sMid).recvPub = (numaToS s).recvPub := by
      simp [numaToS, had_eq, haok_d]
    simp only [pOutcome, hnone, ↓reduceIte]
    rw [numaToS_withS, hsp_mid, hrp_mid, applySend_with_sendPub]
    have hrp_apply : (applySend (c.conn.onSend resOk) (numaToS s)).recvPub =
        (numaToS s).recvPub :=
      (applySend_d (c.conn.onSend resOk) (numaToS s)).2.2.2.2
    rw [← hrp_apply]
  have hci' := inv_pOutcome (c := ⟨c.conn, c.policy⟩) hc h.caller hstep
  refine {
    caller := hci'
    p_len := hlenP
    d_len := by change sMid.recvSubs.length = c.numSubsD; rw [hr]; exact h.d_len
    p_held := by
      intro hp
      have hp' : allPSubsDone sMid = false := by
        simpa [numaWithS, allPSubsDone] using hp
      rw [hap1] at hp'; cases hp'
    d_held := by
      intro hd
      have hd_s : allDSubsDone s = false := by
        simpa [numaWithS, allDSubsDone, hr] using hd
      have hdh := h.d_held hd_s
      have hds := (applySend_d (c.conn.onSend resOk) (numaToS s)).2.1
      simpa [numaWithS, numaToS, hdh] using hds
    p_mgr_active := by
      intro hp
      have hp' : allPSubsDone sMid = false := by
        simpa [numaWithS, allPSubsDone] using hp
      rw [hap1] at hp'; cases hp'
    p_mgr_done := by intro _; simpa [numaWithS] using hpm
    d_mgr_active := by
      intro hd
      have hd_s : allDSubsDone s = false := by
        simpa [numaWithS, allDSubsDone, hr] using hd
      simpa [numaWithS, hdm, hr] using h.d_mgr_active hd_s
    d_mgr_done := by
      intro hd
      have hd_s : allDSubsDone s = true := by
        simpa [numaWithS, allDSubsDone, hr] using hd
      simpa [numaWithS, hdm] using h.d_mgr_done hd_s }

private theorem numaInv_pSub {c : NumaCfg} (hP : 0 < c.numSubsP)
    (hpol : c.numaPolicy = .settledCounts) (hc : Contract c.conn)
    {s s' : NumaS} {sub : Nat} {ok : Bool}
    (h : NumaInv c s) (hs : numaPSub c sub ok s = some s') : NumaInv c s' := by
  unfold numaPSub at hs
  cases hget : s.sendSubs[sub]? with
  | none => simp [hget] at hs
  | some v =>
    cases v with
    | some _ => simp [hget] at hs
    | none =>
      simp only [hget, hpol, Option.some.injEq] at hs
      have hlen' : (s.sendSubs.set sub (some ok)).length = c.numSubsP := by
        rw [List.length_set]; exact h.p_len
      have hlt_old : countSome s.sendSubs < c.numSubsP := by
        rw [← h.p_len]; exact countSome_lt_of_getElem?_none hget
      have hap0 : allPSubsDone s = false := by
        unfold allPSubsDone; rw [allSubsDone_eq_false_iff_lt, h.p_len]; exact hlt_old
      have hpm : s.pMgr = { doneSendingCounts := countOk s.sendSubs,
                            failedRecvingCounts := countFail s.sendSubs } :=
        h.p_mgr_active hap0
      have hsum_old : countOk s.sendSubs + countFail s.sendSubs = countSome s.sendSubs :=
        (countSome_eq_add s.sendSubs).symm
      have hok' := countOk_set_none ok hget
      have hfail' := countFail_set_none ok hget
      have hsome' := countSome_set_none ok hget
      by_cases hlast : countSome s.sendSubs + 1 < c.numSubsP
      · have hstep := stepSend_stutter (n := c.numSubsP) (okCnt := countOk s.sendSubs)
          (failCnt := countFail s.sendSubs) (ok := ok) (by omega)
        rw [hpm, hstep] at hs
        simp only [rawToSendSignal, applySend, numaWithS, numaToS] at hs
        rw [← hs]
        have hap1 : allPSubsDone { s with sendSubs := s.sendSubs.set sub (some ok) } = false := by
          unfold allPSubsDone; rw [allSubsDone_eq_false_iff_lt]
          simp [hsome', hlen', hlast]
        exact numaInv_pStutter_helper h hlen' hap0 hap1 rfl rfl
          (by simp [hok', hfail']) ⟨rfl, rfl, rfl, rfl, rfl⟩
      · have heq : countOk s.sendSubs + countFail s.sendSubs + 1 = c.numSubsP := by omega
        let resOk : Bool := (countFail s.sendSubs + if ok then 0 else 1) == 0
        have hstep := stepSend_settle (n := c.numSubsP) (okCnt := countOk s.sendSubs)
          (failCnt := countFail s.sendSubs) (ok := ok) hP heq
        have hres : (if (countFail s.sendSubs + if ok then 0 else 1) = 0
            then RawReport.doneSending else .failedRecving) =
            (if resOk then .doneSending else .failedRecving) := by
          by_cases hf : (countFail s.sendSubs + if ok then 0 else 1) = 0 <;>
            simp [resOk, hf]
        rw [hpm, hstep, hres, rawSend_settled] at hs
        rw [← hs]
        have hap1 : allPSubsDone
            { s with sendSubs := s.sendSubs.set sub (some ok), pMgr := {} } = true := by
          unfold allPSubsDone; rw [allSubsDone_iff_countSome]
          simp [hsome', hlen']; omega
        have haok : allPSubsOk
            { s with sendSubs := s.sendSubs.set sub (some ok), pMgr := {} } = resOk := by
          unfold allPSubsOk
          rw [allSubsOk_of_done_eq _ hap1]
          simp [hfail', resOk]
        exact numaInv_pSettled_helper hc h hlen' hap0 hap1 haok rfl rfl rfl

private theorem numaInv_dStutter_helper {c : NumaCfg} {s sMid : NumaS}
    (h : NumaInv c s)
    (hlenD : sMid.recvSubs.length = c.numSubsD)
    (had0 : allDSubsDone s = false)
    (had1 : allDSubsDone sMid = false)
    (hp : sMid.sendSubs = s.sendSubs)
    (hpm : sMid.pMgr = s.pMgr)
    (hdm : sMid.dMgr = { doneRecvingCounts := countOk sMid.recvSubs,
                         failedRecvingCounts := countFail sMid.recvSubs,
                         reqExpected := numaInitDExpected c })
    (hfields : sMid.pHeld = s.pHeld ∧ sMid.dStatus = s.dStatus ∧
               sMid.dHeld = s.dHeld ∧ sMid.dFinRecv = s.dFinRecv ∧
               sMid.dFailRecv = s.dFailRecv) :
    NumaInv c sMid := by
  have hap_eq : allPSubsDone sMid = allPSubsDone s := by simp [allPSubsDone, hp]
  have haok_p : allPSubsOk sMid = allPSubsOk s := by simp [allPSubsOk, hp]
  have htoS : numaToS sMid = numaToS s := by
    rcases hfields with ⟨h1, h2, h3, h4, h5⟩
    simp [numaToS, had0, had1, hap_eq, haok_p, h1, h2, h3, h4, h5]
  refine {
    caller := by rw [htoS]; exact h.caller
    p_len := by rw [hp]; exact h.p_len
    d_len := hlenD
    p_held := by intro hps; rw [hfields.1]; exact h.p_held (by rwa [← hap_eq])
    d_held := by intro _; rw [hfields.2.2.1]; exact h.d_held had0
    p_mgr_active := by
      intro hps
      have hp0 : allPSubsDone s = false := by rwa [← hap_eq]
      simpa [hpm, hp] using h.p_mgr_active hp0
    p_mgr_done := by
      intro hps
      have hp0 : allPSubsDone s = true := by rwa [← hap_eq]
      simpa [hpm] using h.p_mgr_done hp0
    d_mgr_active := by intro _; exact hdm
    d_mgr_done := by rw [had1]; intro hc; cases hc }

private theorem numaInv_dSettled_helper {c : NumaCfg} (hc : Contract c.conn)
    {s sMid : NumaS} {resOk : Bool}
    (h : NumaInv c s)
    (hlenD : sMid.recvSubs.length = c.numSubsD)
    (had0 : allDSubsDone s = false)
    (had1 : allDSubsDone sMid = true)
    (haok : allDSubsOk sMid = resOk)
    (hp : sMid.sendSubs = s.sendSubs)
    (hpm : sMid.pMgr = s.pMgr)
    (hdm : sMid.dMgr = {}) :
    NumaInv c (numaWithS sMid (applyRecv c.policy (c.conn.onRecv resOk) (numaToS s))) := by
  have hap_eq : allPSubsDone sMid = allPSubsDone s := by simp [allPSubsDone, hp]
  have haok_p : allPSubsOk sMid = allPSubsOk s := by simp [allPSubsOk, hp]
  have hstep : dOutcome ⟨c.conn, c.policy⟩ resOk (numaToS s) =
      some (numaToS (numaWithS sMid (applyRecv c.policy (c.conn.onRecv resOk) (numaToS s)))) := by
    have hnone : (numaToS s).recvPub = none := by simp [numaToS, had0]
    have hrp_mid : (numaToS sMid).recvPub = some resOk := by simp [numaToS, had1, haok]
    have hsp_mid : (numaToS sMid).sendPub = (numaToS s).sendPub := by
      simp [numaToS, hap_eq, haok_p]
    simp only [dOutcome, hnone, ↓reduceIte]
    rw [numaToS_withS, hrp_mid, hsp_mid, applyRecv_with_recvPub]
    have hsp_apply : (applyRecv c.policy (c.conn.onRecv resOk) (numaToS s)).sendPub =
        (numaToS s).sendPub :=
      (applyRecv_p c.policy (c.conn.onRecv resOk) (numaToS s)).2
    rw [← hsp_apply]
  have hci' := inv_dOutcome (c := ⟨c.conn, c.policy⟩) hc h.caller hstep
  refine {
    caller := hci'
    p_len := by change sMid.sendSubs.length = c.numSubsP; rw [hp]; exact h.p_len
    d_len := hlenD
    p_held := by
      intro hps
      have hp_s : allPSubsDone s = false := by
        simpa [numaWithS, allPSubsDone, hp] using hps
      have hph := h.p_held hp_s
      have hpr := (applyRecv_p c.policy (c.conn.onRecv resOk) (numaToS s)).1
      simpa [numaWithS, numaToS, hph] using hpr
    d_held := by
      intro hd
      have hd' : allDSubsDone sMid = false := by
        simpa [numaWithS, allDSubsDone] using hd
      rw [had1] at hd'; cases hd'
    p_mgr_active := by
      intro hps
      have hp_s : allPSubsDone s = false := by
        simpa [numaWithS, allPSubsDone, hp] using hps
      simpa [numaWithS, hpm, hp] using h.p_mgr_active hp_s
    p_mgr_done := by
      intro hps
      have hp_s : allPSubsDone s = true := by
        simpa [numaWithS, allPSubsDone, hp] using hps
      simpa [numaWithS, hpm] using h.p_mgr_done hp_s
    d_mgr_active := by
      intro hd
      have hd' : allDSubsDone sMid = false := by
        simpa [numaWithS, allDSubsDone] using hd
      rw [had1] at hd'; cases hd'
    d_mgr_done := by intro _; simpa [numaWithS] using hdm }

private theorem numaInv_dSub {c : NumaCfg}
    (hpol : c.numaPolicy = .settledCounts) (hc : Contract c.conn)
    {s s' : NumaS} {sub : Nat} {ok : Bool}
    (h : NumaInv c s) (hs : numaDSub c sub ok s = some s') : NumaInv c s' := by
  unfold numaDSub at hs
  cases hget : s.recvSubs[sub]? with
  | none => simp [hget] at hs
  | some v =>
    cases v with
    | some _ => simp [hget] at hs
    | none =>
      simp only [hget, hpol, Option.some.injEq] at hs
      have hlen' : (s.recvSubs.set sub (some ok)).length = c.numSubsD := by
        rw [List.length_set]; exact h.d_len
      have hlt_old : countSome s.recvSubs < c.numSubsD := by
        rw [← h.d_len]; exact countSome_lt_of_getElem?_none hget
      have had0 : allDSubsDone s = false := by
        unfold allDSubsDone; rw [allSubsDone_eq_false_iff_lt, h.d_len]; exact hlt_old
      have hdm : s.dMgr = { doneRecvingCounts := countOk s.recvSubs,
                            failedRecvingCounts := countFail s.recvSubs,
                            reqExpected := if c.setExpected then some c.numSubsD else none } := by
        simpa [numaInitDExpected] using h.d_mgr_active had0
      have hsum_old : countOk s.recvSubs + countFail s.recvSubs = countSome s.recvSubs :=
        (countSome_eq_add s.recvSubs).symm
      have hok' := countOk_set_none ok hget
      have hfail' := countFail_set_none ok hget
      have hsome' := countSome_set_none ok hget
      by_cases hlast : countSome s.recvSubs + 1 < c.numSubsD
      · have hstep := stepRecv_stutter (n := c.numSubsD) (okCnt := countOk s.recvSubs)
          (failCnt := countFail s.recvSubs) (setExp := c.setExpected) (ok := ok) (by omega)
        rw [hdm, hstep] at hs
        simp only [rawToRecvSignal, applyRecv, numaWithS, numaToS] at hs
        rw [← hs]
        have had1 : allDSubsDone { s with recvSubs := s.recvSubs.set sub (some ok) } = false := by
          unfold allDSubsDone; rw [allSubsDone_eq_false_iff_lt]
          simp [hsome', hlen', hlast]
        exact numaInv_dStutter_helper h hlen' had0 had1 rfl rfl
          (by simp [hok', hfail', numaInitDExpected]) ⟨rfl, rfl, rfl, rfl, rfl⟩
      · have heq : countOk s.recvSubs + countFail s.recvSubs + 1 = c.numSubsD := by omega
        let resOk : Bool := (countFail s.recvSubs + if ok then 0 else 1) == 0
        have hstep := stepRecv_settle (n := c.numSubsD) (okCnt := countOk s.recvSubs)
          (failCnt := countFail s.recvSubs) (setExp := c.setExpected) (ok := ok) heq
        have hres : (if (countFail s.recvSubs + if ok then 0 else 1) = 0
            then RawReport.doneRecving else .failedRecving) =
            (if resOk then .doneRecving else .failedRecving) := by
          by_cases hf : (countFail s.recvSubs + if ok then 0 else 1) = 0 <;>
            simp [resOk, hf]
        rw [hdm, hstep, hres, rawRecv_settled] at hs
        rw [← hs]
        have had1 : allDSubsDone
            { s with recvSubs := s.recvSubs.set sub (some ok), dMgr := {} } = true := by
          unfold allDSubsDone; rw [allSubsDone_iff_countSome]
          simp [hsome', hlen']; omega
        have haok : allDSubsOk
            { s with recvSubs := s.recvSubs.set sub (some ok), dMgr := {} } = resOk := by
          unfold allDSubsOk
          rw [allSubsOk_of_done_eq _ had1]
          simp [hfail', resOk]
        exact numaInv_dSettled_helper hc h hlen' had0 had1 haok rfl rfl rfl

private theorem numaInv_promote {c : NumaCfg} {s s' : NumaS}
    (h : NumaInv c s) (hs : numaPromote s = some s') : NumaInv c s' := by
  unfold numaPromote at hs
  cases hp : promote (numaToS s) with
  | none => simp [hp] at hs
  | some b =>
    simp only [hp, Option.map_some, Option.some.injEq] at hs
    subst hs
    have hci' := inv_promote h.caller hp
    have had_true : allDSubsDone s = true := by
      cases hd : allDSubsDone s
      · have hnone : (numaToS s).recvPub = none := by simp [numaToS, hd]
        have hfr : s.dFinRecv = false := (h.caller.d_none hnone).2.1
        simp [promote, numaToS, hfr] at hp
      · rfl
    have hpres : b.pHeld = s.pHeld ∧
        b.sendPub = (numaToS s).sendPub ∧
        b.recvPub = (numaToS s).recvPub := by
      unfold promote at hp
      split at hp
      · split at hp <;> simp only [Option.some.injEq] at hp <;> subst hp <;> exact ⟨rfl, rfl, rfl⟩
      · simp at hp
    have htoS : numaToS (numaWithS s b) = b := by
      rw [numaToS_withS, ← hpres.2.1, ← hpres.2.2]
    refine {
      caller := by rw [htoS]; exact hci'
      p_len := h.p_len
      d_len := h.d_len
      p_held := by
        intro hpa
        have hpa0 : allPSubsDone s = false := by
          simpa [numaWithS, allPSubsDone] using hpa
        simpa [numaWithS, hpres.1] using h.p_held hpa0
      d_held := by
        intro hda
        have hda0 : allDSubsDone s = false := by
          simpa [numaWithS, allDSubsDone] using hda
        rw [had_true] at hda0; cases hda0
      p_mgr_active := by
        intro hpa
        have hpa0 : allPSubsDone s = false := by
          simpa [numaWithS, allPSubsDone] using hpa
        simpa [numaWithS] using h.p_mgr_active hpa0
      p_mgr_done := by
        intro hpa
        have hpa0 : allPSubsDone s = true := by
          simpa [numaWithS, allPSubsDone] using hpa
        simpa [numaWithS] using h.p_mgr_done hpa0
      d_mgr_active := by
        intro hda
        have hda0 : allDSubsDone s = false := by
          simpa [numaWithS, allDSubsDone] using hda
        rw [had_true] at hda0; cases hda0
      d_mgr_done := by intro _; simpa [numaWithS] using h.d_mgr_done had_true }

private theorem numaInv_finish {c : NumaCfg} {s s' : NumaS}
    (h : NumaInv c s) (hs : numaFinish s = some s') : NumaInv c s' := by
  unfold numaFinish at hs
  cases hf : finish (numaToS s) with
  | none => simp [hf] at hs
  | some b =>
    simp only [hf, Option.map_some, Option.some.injEq] at hs
    subst hs
    have hci' := inv_finish h.caller hf
    have hpres : b.pHeld = s.pHeld ∧
        b.sendPub = (numaToS s).sendPub ∧
        b.recvPub = (numaToS s).recvPub := by
      unfold finish at hf
      split at hf
      · simp only [Option.some.injEq] at hf; subst hf; exact ⟨rfl, rfl, rfl⟩
      · simp only [Option.some.injEq] at hf; subst hf; exact ⟨rfl, rfl, rfl⟩
      · simp only [Option.some.injEq] at hf; subst hf; exact ⟨rfl, rfl, rfl⟩
      · simp at hf
    have htoS : numaToS (numaWithS s b) = b := by
      rw [numaToS_withS, ← hpres.2.1, ← hpres.2.2]
    refine {
      caller := by rw [htoS]; exact hci'
      p_len := h.p_len
      d_len := h.d_len
      p_held := by
        intro hpa
        have hpa0 : allPSubsDone s = false := by
          simpa [numaWithS, allPSubsDone] using hpa
        simpa [numaWithS, hpres.1] using h.p_held hpa0
      d_held := by
        intro hda
        have hda0 : allDSubsDone s = false := by
          simpa [numaWithS, allDSubsDone] using hda
        have hnone : (numaToS s).recvPub = none := by simp [numaToS, hda0]
        obtain ⟨hst, hfr, _⟩ := h.caller.d_none hnone
        have hdh0 := h.d_held hda0
        cases hst with
        | inl hw =>
          change s.dStatus = .waitingRemoteKv at hw
          change s.dFinRecv = false at hfr
          simp [finish, numaToS, hw, hdh0, hfr] at hf
          subst hf; rfl
        | inr hfin =>
          change s.dStatus = .finished at hfin
          simp [finish, numaToS, hfin] at hf
      p_mgr_active := by
        intro hpa
        have hpa0 : allPSubsDone s = false := by
          simpa [numaWithS, allPSubsDone] using hpa
        simpa [numaWithS] using h.p_mgr_active hpa0
      p_mgr_done := by
        intro hpa
        have hpa0 : allPSubsDone s = true := by
          simpa [numaWithS, allPSubsDone] using hpa
        simpa [numaWithS] using h.p_mgr_done hpa0
      d_mgr_active := by
        intro hda
        have hda0 : allDSubsDone s = false := by
          simpa [numaWithS, allDSubsDone] using hda
        simpa [numaWithS] using h.d_mgr_active hda0
      d_mgr_done := by
        intro hda
        have hda0 : allDSubsDone s = true := by
          simpa [numaWithS, allDSubsDone] using hda
        simpa [numaWithS] using h.d_mgr_done hda0 }

private theorem numaInv_recycle {c : NumaCfg} (hP : 0 < c.numSubsP) (hD : 0 < c.numSubsD)
    {s s' : NumaS} (h : NumaInv c s) (hs : numaRecycle c s = some s') : NumaInv c s' := by
  unfold numaRecycle at hs
  split at hs
  · rename_i hcond
    simp only [Bool.and_eq_true] at hcond
    obtain ⟨⟨⟨hap, had⟩, _⟩, _⟩ := hcond
    have hpm : s.pMgr = {} := h.p_mgr_done hap
    have hdm : s.dMgr = {} := h.d_mgr_done had
    simp only [Option.some.injEq] at hs
    have heq : s' = numaInit c := by
      rw [← hs, hpm, hdm]
      cases hse : c.setExpected <;> simp [numaInit, numaInitDExpected, hse]
    rw [heq]
    exact numaInv_init hP hD
  · simp at hs

theorem numaStep_inv {c : NumaCfg} (hP : 0 < c.numSubsP) (hD : 0 < c.numSubsD)
    (hpol : c.numaPolicy = .settledCounts) (hc : Contract c.conn)
    {s s' : NumaS} {e : NumaEv} (h : NumaInv c s) (hs : numaStep c s e = some s') :
    NumaInv c s' := by
  cases e with
  | pSub sub ok => exact numaInv_pSub hP hpol hc h hs
  | dSub sub ok => exact numaInv_dSub hpol hc h hs
  | promote => exact numaInv_promote h hs
  | finish => exact numaInv_finish h hs
  | recycle => exact numaInv_recycle hP hD h hs

theorem numa_settledCounts_inv {c : NumaCfg} (hP : 0 < c.numSubsP) (hD : 0 < c.numSubsD)
    (hpol : c.numaPolicy = .settledCounts) (hc : Contract c.conn)
    {s : NumaS} (hr : (numaSys c).Reachable s) :
    NumaInv c s :=
  (numaSys c).reachable_induction (numaInv_init hP hD)
    (fun _ _ _ h hs => numaStep_inv hP hD hpol hc h hs) hr

/-- Under `NumaPolicy.settledCounts` and any connector meeting `Contract`, across
unbounded `recycle` (`req_id` reuse) rounds, for any independent `numSubsP ≥ 1`
and `numSubsD ≥ 1`, both failure policies, and either `StartRead` overload
(`setExpected`), no reachable state ever frees HBM while a sub-manager is still
unpublished, leaks blocks on P or D, or decodes unwritten KV. -/
theorem numa_settledCounts_safe {c : NumaCfg} (hP : 0 < c.numSubsP) (hD : 0 < c.numSubsD)
    (hpol : c.numaPolicy = .settledCounts) (hc : Contract c.conn)
    {s : NumaS} (hr : (numaSys c).Reachable s) :
    NumaSafe s :=
  numaInv_safe (numa_settledCounts_inv hP hD hpol hc hr)

/-- Under `NumaPolicy.settledCounts` and `Contract`, for any independent
`numSubsP ≥ 1` and `numSubsD ≥ 1`, once all participating sub-managers on P
(resp. D) have settled, all per-request map entries in `pMgr` (resp. `dMgr`) are
erased (`{}`). -/
theorem numa_settledCounts_maps_clean {c : NumaCfg} (hP : 0 < c.numSubsP) (hD : 0 < c.numSubsD)
    (hpol : c.numaPolicy = .settledCounts) (hc : Contract c.conn)
    {s : NumaS} (hr : (numaSys c).Reachable s) :
    (allPSubsDone s = true → s.pMgr = {}) ∧
    (allDSubsDone s = true → s.dMgr = {}) := by
  have h := numa_settledCounts_inv hP hD hpol hc hr
  exact ⟨h.p_mgr_done, h.d_mgr_done⟩

/-! ## Exhaustive state-space searches and concrete traces -/

/-- Every instance of every `NumaEv` constructor for `(numSubsP, numSubsD)`. -/
def numaAllEvents (numSubsP numSubsD : Nat) : List NumaEv :=
  (List.range numSubsP).flatMap (fun i => [.pSub i true, .pSub i false]) ++
  (List.range numSubsD).flatMap (fun i => [.dSub i true, .dSub i false]) ++
  [.promote, .finish, .recycle]

def numaSearch (c : NumaCfg) (events : List NumaEv := numaAllEvents c.numSubsP c.numSubsD)
    (fuel : Nat := 24) : ModelCheck.Result NumaEv :=
  ModelCheck.check (numaSys c) events numaViolates fuel

def numaHasCounterexample (c : NumaCfg) : Bool :=
  match numaSearch c with
  | .counterexample _ => true
  | _ => false

def numaView (s : NumaS) : View := view (numaToS s)

-- Under `NumaPolicy.settledCounts` the search closes with `.safe` across
-- symmetric `(2, 2)` and `(1, 1)` configs, asymmetric `(1, 2)` / `(2, 1)`, and
-- 3-sub-manager `(1, 3)` / `(3, 1)`:
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .recompute, .settledCounts, 2, 2, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, false⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .recompute, .settledCounts, 2, 2, false⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 1, 1, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .recompute, .settledCounts, 1, 1, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 1, 1, false⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .recompute, .settledCounts, 1, 1, false⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 1, 2, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 2, 1, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .fail, .settledCounts, 1, 3, true⟩ = .safe
#guard numaSearch ⟨connectorTwoChannel, .recompute, .settledCounts, 3, 1, false⟩ = .safe

-- `NumaPolicy.eagerFailSet` finds a counterexample at `(2, 2)`, `(1, 1)`, `(1, 3)`, and `(3, 1)`,
-- under either `StartRead` overload:
#guard numaHasCounterexample ⟨connectorTwoChannel, .fail, .eagerFailSet, 2, 2, true⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .recompute, .eagerFailSet, 2, 2, true⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .fail, .eagerFailSet, 1, 1, true⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .recompute, .eagerFailSet, 1, 1, true⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .fail, .eagerFailSet, 2, 2, false⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .fail, .eagerFailSet, 1, 1, false⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .fail, .eagerFailSet, 1, 3, true⟩ = true
#guard numaHasCounterexample ⟨connectorTwoChannel, .fail, .eagerFailSet, 3, 1, false⟩ = true

/-! ### `NumaPolicy.settledCounts` traces (`process_completion`)

The wrapper tests drive `NumaAwareKVCacheManager::CompleteReadRaw` over
`MockSubManager`s whose `CompleteReadRaw()` returns the lists the test pushes;
there is no connector or scheduler, so a test is replayed by its `pSub` / `dSub`
reports and read through the emitted `RawReport` (`numaStepSend` /
`numaStepRecv`) or, on `numaSys`, through the engine state the report produces
under `connectorTwoChannel` (`.finished` with `dHeld = false` for a consumer
`failed_recving` under `Policy.fail`, `pHeld = false` for a producer report).

The seven barrier tests replayed first never call `StartRead`: they push ids
into the mocks' lists and poll, so `req_expected_counts_` has no entry and
`expected` is `sub_managers_.size()`. Their replays therefore run with
`setExpected = false` (`reqExpected = none`).
`KVCacheManagerWrapperTest.StartReadUnifiedMultiEndpointMultiSubManager` is
the one test that calls `StartRead(remote_descriptors)` and then polls the
barrier; it is replayed with `setExpected = true`. An empty poll in a test
(nothing pushed, nothing returned) is replayed as "no `pSub` / `dSub` is
enabled". -/

/-- `KVCacheManagerWrapperTest.FailureWaitsForSiblingSubManagersBeforeEmittingFailedRecving`
(`numSubsP = 2, numSubsD = 2`): sub-manager 0 fails while sub-manager 1 is still
running H2D — `process_completion` sees `f_count = 1 < expected = 2` and emits
nothing (`dHeld = true`, `dMgr.failedRecvingCounts = 1`). When sub-manager 1
finishes (`ok = true`), `failed_recving` is emitted, D frees, and `dMgr` clears. -/
theorem trace_settledCounts_recv_fail_waits_for_sibling :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, false⟩
    ((numaSys c).run [.dSub 0 false]).map
      (fun s => (s.dMgr.failedRecvingCounts, numaView s, numaEarlyFree s)) =
      some (1, ⟨true, .waitingRemoteKv, true, false, false⟩, false) ∧
    ((numaSys c).run [.dSub 0 false, .dSub 1 true]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .finished, false, false, false⟩) ∧
    ((numaSys c).run
      [.dSub 0 false, .dSub 1 true, .pSub 0 true, .pSub 1 true,
       .recycle, .dSub 0 true, .dSub 1 true, .promote]).map numaView =
      some ⟨true, .decoding, true, false, false⟩ := by
  decide

/-- `KVCacheManagerWrapperTest.FailureWhenAllSubManagersFailEmitsFailedRecvingOnce`
and `KVCacheManagerWrapperTest.RecvFirstThenFailureWaitsForSubManagersAndEmitsFailure`
(`numSubsP = 2, numSubsD = 2`): the first report emits nothing; the second
emits `failed_recving` once and clears the maps (`dSub` refused thereafter). -/
theorem trace_settledCounts_recv_second_report_emits_failure_once :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, false⟩
    (numaStepRecv .settledCounts 2 false {}).2 = none ∧
    (numaStepRecv .settledCounts 2 false { failedRecvingCounts := 1 }) =
      ({}, some .failedRecving) ∧
    (numaStepRecv .settledCounts 2 true {}).2 = none ∧
    (numaStepRecv .settledCounts 2 false { doneRecvingCounts := 1 }) =
      ({}, some .failedRecving) ∧
    ((numaSys c).run [.dSub 0 false, .dSub 1 false]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .finished, false, false, false⟩) ∧
    (numaSys c).run [.dSub 0 false, .dSub 1 false, .dSub 0 false] = none ∧
    ((numaSys c).run [.dSub 0 true, .dSub 1 false]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .finished, false, false, false⟩) := by
  decide

/-- `KVCacheManagerWrapperTest.SendFailureWaitsForSiblingSubManagersBeforeEmittingFailedRecving`
(`numSubsP = 2, numSubsD = 2`): either arrival order with one failure and one
success waits for both producer sub-managers, emits `failed_recving`, and frees P. -/
theorem trace_settledCounts_send_fail_waits_for_sibling :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, false⟩
    ((numaSys c).run [.pSub 0 true]).map
      (fun s => (s.pMgr.doneSendingCounts, s.pHeld)) = some (1, true) ∧
    (numaStepSend .settledCounts 2 false { doneSendingCounts := 1 }) =
      ({}, some .failedRecving) ∧
    ((numaSys c).run [.pSub 0 true, .pSub 1 false]).map
      (fun s => (s.pMgr, s.pHeld)) = some ({}, false) ∧
    ((numaSys c).run [.pSub 0 false]).map
      (fun s => (s.pMgr.failedRecvingCounts, s.pHeld, numaEarlyFree s)) =
      some (1, true, false) ∧
    ((numaSys c).run [.pSub 0 false, .pSub 1 true]).map
      (fun s => (s.pMgr, s.pHeld)) =
      some ({}, false) := by
  decide

/-- `KVCacheManagerWrapperTest.VotingConsensusPromotesDoneRecvingOnlyWhenAllAgree`
and `KVCacheManagerWrapperTest.VotingConsensusPromotesDoneSendingOnlyWhenAllAgree`
(`numSubsP = 2, numSubsD = 2`): one successful sub-manager emits nothing; the
second emits `done_recving` (resp. `done_sending`) and clears the maps. -/
theorem trace_settledCounts_voting_consensus :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, false⟩
    (numaStepRecv .settledCounts 2 true {}).2 = none ∧
    (numaStepRecv .settledCounts 2 true { doneRecvingCounts := 1 }) =
      ({}, some .doneRecving) ∧
    (numaStepSend .settledCounts 2 true {}).2 = none ∧
    (numaStepSend .settledCounts 2 true { doneSendingCounts := 1 }) = ({}, some .doneSending) ∧
    ((numaSys c).run [.dSub 0 true, .dSub 1 true, .promote]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .decoding, true, false, false⟩) ∧
    ((numaSys c).run [.pSub 0 true, .pSub 1 true]).map
      (fun s => (s.pMgr, s.pHeld)) = some ({}, false) := by
  decide

/-- `KVCacheManagerWrapperTest.SingleSubManagerFailureEmitsImmediatelyAndCleansUp`
(`numSubsP = 1, numSubsD = 1`): failure emits immediately and clears maps, so
subsequent `req_id` reuses complete cleanly. -/
theorem trace_settledCounts_single_sub_fail_and_reuse :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 1, 1, false⟩
    (numaStepRecv .settledCounts 1 false {}) = ({}, some .failedRecving) ∧
    ((numaSys c).run [.dSub 0 false]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .finished, false, false, false⟩) ∧
    ((numaSys c).run
      [.pSub 0 false, .dSub 0 false, .recycle,
       .pSub 0 false, .dSub 0 false, .recycle,
       .pSub 0 true, .dSub 0 true, .promote]).map
      (fun s => (s.pMgr, s.dMgr, numaView s)) =
      some ({}, {}, ⟨false, .decoding, true, false, false⟩) := by
  decide

/-- `KVCacheManagerWrapperTest.StartReadUnifiedMultiEndpointMultiSubManager`
(`numSubsP = 2, numSubsD = 2, setExpected = true`): `StartRead(remote_descriptors)`
sets `req_expected_counts_[req_id] = 2`, withholding emission until both
sub-managers finish. -/
theorem trace_settledCounts_start_read_descriptors_barrier :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 2, 2, true⟩
    (numaInit c).dMgr = { reqExpected := some 2 } ∧
    (numaStepRecv .settledCounts 2 true { reqExpected := some 2 }) =
      ({ doneRecvingCounts := 1, reqExpected := some 2 }, none) ∧
    (numaStepRecv .settledCounts 2 true { doneRecvingCounts := 1, reqExpected := some 2 }) =
      ({}, some .doneRecving) ∧
    ((numaSys c).run [.dSub 0 true]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({ doneRecvingCounts := 1, reqExpected := some 2 },
            ⟨true, .waitingRemoteKv, true, false, false⟩) ∧
    ((numaSys c).run [.dSub 0 true, .dSub 1 true, .promote]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .decoding, true, false, false⟩) := by
  decide

/-- Three-sub-manager mixed-outcome trace (`numSubsP = 2, numSubsD = 3,
setExpected = true`): `dSub 0` succeeds and `dSub 1` fails while `dSub 2` is
still in flight — `dMgr` holds `(r=1, f=1)`, `dHeld` stays `true`, and
`numaEarlyFree = false`. When `dSub 2` succeeds, `failed_recving` emits, D frees,
and `dMgr` clears; after P settles and `recycle` reuses `req_id`, a healthy
3-sub-manager receive promotes to `.decoding`. -/
theorem trace_settledCounts_three_subs_mixed_outcome :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .settledCounts, 2, 3, true⟩
    ((numaSys c).run [.dSub 0 true, .dSub 1 false]).map
      (fun s => (s.dMgr, s.dHeld, numaEarlyFree s)) =
      some ({ doneRecvingCounts := 1, failedRecvingCounts := 1, reqExpected := some 3 },
            true, false) ∧
    ((numaSys c).run [.dSub 0 true, .dSub 1 false, .dSub 2 true]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .finished, false, false, false⟩) ∧
    ((numaSys c).run
      [.dSub 0 true, .dSub 1 false, .dSub 2 true, .pSub 0 true, .pSub 1 true,
       .recycle, .dSub 0 true, .dSub 1 true, .dSub 2 true, .promote]).map
      (fun s => (s.dMgr, numaView s)) =
      some ({}, ⟨true, .decoding, true, false, false⟩) := by
  decide

/-! ### `NumaPolicy.eagerFailSet` counterexample traces (mutant) -/

/-- **Mutant `eagerFailSet`, consumer premature HBM free (`numSubsP = 2, numSubsD = 2`).**
Consumer sub-manager 0 fails while sub-manager 1 still has H2D in flight: the
mutant emits `failed_recving` at once, freeing `dHeld = false` early. -/
theorem trace_eagerFailSet_recv_early_free :
    let cFail : NumaCfg := ⟨connectorTwoChannel, .fail, .eagerFailSet, 2, 2, true⟩
    let cRec : NumaCfg := ⟨connectorTwoChannel, .recompute, .eagerFailSet, 2, 2, true⟩
    ((numaSys cFail).run [.dSub 0 false]).map
      (fun s => (s.recvSubs[1]?, s.dHeld, numaEarlyFree s)) =
      some (some none, false, true) ∧
    ((numaSys cRec).run [.dSub 0 false, .promote]).map
      (fun s => (s.recvSubs[1]?, s.dHeld, numaEarlyFree s)) =
      some (some none, false, true) := by
  decide

/-- **Mutant `eagerFailSet`, producer premature HBM free (`numSubsP = 2, numSubsD = 2`).**
Producer sub-manager 0 fails while sub-manager 1 still has D2H in flight: the
mutant emits `failed_recving` at once, freeing `pHeld = false` early. -/
theorem trace_eagerFailSet_send_early_free :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .eagerFailSet, 2, 2, true⟩
    ((numaSys c).run [.pSub 0 false]).map
      (fun s => (s.sendSubs[1]?, s.pHeld, numaEarlyFree s)) =
      some (some none, false, true) := by
  decide

/-- **Mutant `eagerFailSet` at `(1, 1)`: failure set is never erased on failure,
leaking blocks on `req_id` reuse (**N3**).**
Round 1 fails on P and D and recycles `req_id`; in Round 2, repeated failures
are dropped (`numaLeakP = true`, `numaLeakD = true`) and a healthy retry
suppresses `done_recving` (`numaLeakD = true`). -/
theorem trace_eagerFailSet_single_sub_reuse_leaks :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .eagerFailSet, 1, 1, true⟩
    ((numaSys c).run
      [.pSub 0 false, .dSub 0 false, .recycle,
       .pSub 0 false, .dSub 0 false]).map
      (fun s => (numaLeakP s, numaLeakD s)) =
      some (true, true) ∧
    ((numaSys c).run
      [.pSub 0 false, .dSub 0 false, .recycle,
       .dSub 0 true]).map numaLeakD =
      some true := by
  decide

/-- **Mutant `eagerFailSet` at `(2, 2)`: partial failure desynchronizes
`done_recving_counts_`, suppressing Transfer 2's `done_recving` and emitting
premature `done_recving` on Transfer 3 after only 1 of 2 sub-managers finishes.** -/
theorem trace_eagerFailSet_partial_fail_desync_premature_doneRecving :
    let c : NumaCfg := ⟨connectorTwoChannel, .fail, .eagerFailSet, 2, 2, true⟩
    (((numaSys c).run
      [.dSub 0 false, .dSub 1 true, .pSub 0 true, .pSub 1 true,
       .recycle, .dSub 0 true, .dSub 1 true]).map
      (fun s => (s.dMgr.doneRecvingCounts, s.dMgr.failedRecvingSet, numaLeakD s)) =
      some (1, false, true)) ∧
    (let m0 : NumaMgr := { reqExpected := some 2 }
     let (m1, r1a) := numaStepRecv .eagerFailSet 2 false m0
     let (m2, r1b) := numaStepRecv .eagerFailSet 2 true m1
     let (m3, r2a) := numaStepRecv .eagerFailSet 2 true { m2 with reqExpected := some 2 }
     let (m4, r2b) := numaStepRecv .eagerFailSet 2 true m3
     let (_,  r3a) := numaStepRecv .eagerFailSet 2 true { m4 with reqExpected := some 2 }
     (r1a, r1b, r2a, r2b, r3a) =
       (some .failedRecving, none, none, none, some .doneRecving)) := by
  decide

end TpuSyncVerify.Transfer.Caller

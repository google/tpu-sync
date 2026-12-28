import TpuSyncVerify.Transfer.Reshard.StagingMultiRequest.Model

/-! # `StagingMultiRequest.Traces`: executable `by decide` traces

Part of `TpuSyncVerify.Transfer.Reshard.StagingMultiRequest`; the module docstring
and source map live in `StagingMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.Reshard.StagingMultiRequest

open TpuSyncVerify.Transfer.Reshard

private def sendOk : List Pipeline.Ev :=
  [.send (.d2hIssue 0 true), .send .execFinish, .send (.d2hDone 0 true),
   .send (.pushDone 0 true), .send .publish]

private def recvOk : List Pipeline.Ev :=
  [.recv .pushBegin, .landStream 0, .recv (.onPoolReceived 0),
   .recv (.h2dIssue 0 true), .recv (.h2dReady 0), .recv (.h2dDone 0 true),
   .recv (.pushEnd true), .recv .publish]

/-- 1-slot bounded arena: Transfer 0 acquires slot `0`; Transfer 1's lease
acquisition fails (`ResourceExhausted`) and drops its pending claim; after
Transfer 0 publishes `[.kv 0]` and retires, slot `0` returns to `freeSlots` and
Transfer 1 re-arms on the recycled slot and publishes `[.kv 0]`. -/
theorem trace_stagingMulti_bounded_reuse_and_backpressure :
    let s := StagingMulti.sys [0] [1] 1
    let tr : List StagingMultiEv :=
      [.beginArm 1 10 [5], .acquireArmLease 1, .finishArm 1,
       .beginArm 2 20 [5], .acquireArmLease 2] ++
      (sendOk.map (.reqStep 0)) ++ (recvOk.map (.reqStep 0)) ++
      [.retireRecv 0,
       .beginArm 3 20 [5], .acquireArmLease 3, .finishArm 3] ++
      (sendOk.map (.reqStep 1)) ++ (recvOk.map (.reqStep 1)) ++
      [.retireRecv 1]
    (s.run tr).map (fun st =>
      (st.reg.arena.freeSlots,
       st.reqs.map (fun t => (t.uuid, t.recvRetired, t.pipe.dstHbm)))) =
    some ([0], [(10, true, [.kv 0]), (20, true, [.kv 0])]) := by
  decide

/-- 2-slot bounded arena: concurrent transfers `uuid = 10` and `uuid = 20`
requesting the same device block `[5]` receive disjoint slots (`some 0`,
`some 1`), overlap across `.recycleSrc 0`, and both publish `[.kv 0]`. -/
theorem trace_stagingMulti_concurrent_disjoint_slots :
    let s := StagingMulti.sys [0] [1] 2
    let mid : List StagingMultiEv :=
      [.beginArm 1 10 [5], .acquireArmLease 1, .finishArm 1,
       .beginArm 2 20 [5], .acquireArmLease 2, .finishArm 2] ++
      (sendOk.map (.reqStep 0)) ++ [.recycleSrc 0]
    let full : List StagingMultiEv :=
      mid ++
      (sendOk.map (.reqStep 1)) ++
      (recvOk.map (.reqStep 0)) ++ (recvOk.map (.reqStep 1))
    (s.run mid).map (fun st =>
      (st.reg.arena.resolveBlockSlot 10 5, st.reg.arena.resolveBlockSlot 20 5)) =
    some (some 0, some 1) ∧
    (s.run full).map (fun st =>
      st.reqs.map (fun t => (t.pipe.reclaimed, t.pipe.recv.published, t.pipe.dstHbm))) =
    some [(true, some true, [.kv 0]), (false, some true, [.kv 0])] := by
  decide

/-- Shipping `.reserveBeforeLease` rejects a concurrent duplicate-UUID
registration before Phase 2 staging acquisition. -/
theorem trace_stagingMulti_reserveBeforeLease_blocks_duplicate_uuid :
    (StagingMulti.sys [0] [1] 2).run
      [.beginArm 1 7 [5], .beginArm 2 7 [5]] = none := by
  decide

/-- Mutant `.leaseBeforeReserve` on a 2-slot arena: Call 2's rejected duplicate
registration releases Call 1's active staging lease, Call 3 (`uuid = 8`) reuses
slot `0`, and Transfer 0's `landStream` triggers unleased staging corruption
across all transfers' buffers. -/
theorem trace_stagingMulti_mutant_leaseBeforeReserve_corrupts_survivor_hbm :
    let tr : List StagingMultiEv :=
      [.beginArm 1 7 [5], .beginArm 2 7 [5],
       .acquireArmLease 1, .finishArm 1,
       .acquireArmLease 2, .finishArm 2,
       .beginArm 3 8 [12], .acquireArmLease 3, .finishArm 3] ++
      (sendOk.map (.reqStep 0)) ++
      [.reqStep 0 (.recv .pushBegin),
       .reqStep 0 (.landStream 0)]
    ((StagingMulti.sysLeaseBeforeReserve [0] [1] 2).run tr).map (fun st =>
      (st.reg.arena.resolveBlockSlot 7 5,
       st.reg.arena.resolveBlockSlot 8 12,
       st.reqs.map (fun t => t.pipe.dstHbm))) =
    some (none, some 0, [[.junk], [.junk]]) := by
  decide

end TpuSyncVerify.Transfer.Reshard.StagingMultiRequest

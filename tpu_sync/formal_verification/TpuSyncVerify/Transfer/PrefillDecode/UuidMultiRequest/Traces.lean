import TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest.Model

/-! # `UuidMultiRequest.Traces`: executable replay traces

Part of `TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest`; the module
docstring and source map live in `UuidMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

open TpuSyncVerify.Transfer.PrefillDecode

private def send1Ok : List Pipeline.Ev :=
  [.send .start, .send .d2hBegin, .send (.d2hIssue true), .d2hReady 0, .send .d2hEnd,
   .send (.wake true), .send .h2hIssue, .send .sendNext, .h2hDone 0 true]

private def recv1Ok : List Pipeline.Ev :=
  [.recv .pushBegin, .land 0, .h2dBegin 0, .h2dIssue 0 true, .h2dReady 0,
   .recv (.h2dDone true), .recv .pushEnd]

/-- Single-layer, 1-slot, 1-uuid config: pull arrives ahead of `notifyForRead`,
rejects premature `beginPull`, registers via `notifyForRead`, handles idempotent
same-`reqId` and conflicting `startRead`, completes and sweeps send, then reuses
`uuid = 0` inline for a second request (recording both in `doneRecving` and
`doneSending` and `99` in `failedRecving`). -/
theorem trace_uuidMulti_pull_ahead_and_inline_reuse :
    let cfg : UuidTable.Config := { numLayers := 1, numSlots := 1, numUuids := 1 }
    let s := UuidMulti.sys cfg
    let preReg : List UuidMultiEv :=
      [.startRead 10 0, .reqStep 0 .pullWait]
    let full : List UuidMultiEv :=
      preReg ++
      [.notifyForRead 0,
       .startRead 10 0,
       .startRead 99 0,
       .reqStep 0 (.send .beginPull),
       .reqStep 0 (.recv (.pullReply true))] ++
      (send1Ok.map (.reqStep 0)) ++
      (recv1Ok.map (.reqStep 0)) ++
      [.sweepSend 0,
       .startRead 20 0,
       .notifyForRead 1,
       .reqStep 1 (.send .beginPull),
       .reqStep 1 (.recv (.pullReply true))] ++
      (send1Ok.map (.reqStep 1)) ++
      (recv1Ok.map (.reqStep 1)) ++
      [.sweepSend 1, .sweepRecv 1]
    (s.run (preReg ++ [.reqStep 0 (.send .beginPull)])).isNone = true ∧
    (s.run full).map (fun st =>
      (st.decodeTable.freeSlots,
       st.decodeTable.doneRecving,
       st.prefillTable.doneSending,
       st.decodeTable.failedRecving,
       st.reqs.map (fun t => (t.reqId, t.sendRetired, t.recvRetired, t.pipe.decodeHbm)))) =
    some (1, [10, 20], [10, 20], [99],
          [(10, true, true, [.kv 0]), (20, true, true, [.kv 0])]) := by
  exact ⟨by decide, rfl⟩

/-- A live or settled-but-unswept send offer in `prefillTable` blocks
`notifyForRead` on the same UUID even after the receiver side has settled and
been retired inline; once the send drains and sweeps, `notifyForRead`
succeeds. -/
theorem trace_uuidMulti_live_send_blocks_duplicate_notify :
    let cfg : UuidTable.Config := { numLayers := 1, numSlots := 1, numUuids := 1 }
    let s := UuidMulti.sys cfg
    let beforeSweep : List UuidMultiEv :=
      [.startRead 10 0, .notifyForRead 0,
       .reqStep 0 (.send .beginPull),
       .reqStep 0 (.recv (.pullReply true))] ++
      (send1Ok.map (.reqStep 0)) ++
      (recv1Ok.map (.reqStep 0)) ++
      [.startRead 20 0]
    let withWait : List UuidMultiEv :=
      [.startRead 10 0, .notifyForRead 0,
       .reqStep 0 (.recv .cancel),
       .reqStep 0 (.recv (.pullReply false)),
       .startRead 20 0]
    (s.run (withWait ++ [.notifyForRead 1])).isNone = true ∧
    (s.run (withWait ++ [.reqStep 0 (.send .cancel), .sweepSend 0, .notifyForRead 1])).isSome = true ∧
    (s.run (beforeSweep ++ [.notifyForRead 1])).isNone = true ∧
    (s.run (beforeSweep ++ [.sweepSend 0, .notifyForRead 1])).isSome = true := by
  decide

/-- 2-slot, 2-uuid config: concurrent requests saturate `freeSlots = 0`, Request 0
completes send + `sweepSend` + `recyclePrefill` while its receive is still in
flight, and both publish `[.kv 0]`. -/
theorem trace_uuidMulti_backpressure_and_overlap :
    let cfg : UuidTable.Config := { numLayers := 1, numSlots := 2, numUuids := 2 }
    let s := UuidMulti.sys cfg
    let mid : List UuidMultiEv :=
      [.startRead 10 0, .startRead 20 1,
       .notifyForRead 0, .notifyForRead 1,
       .reqStep 0 (.send .beginPull), .reqStep 0 (.recv (.pullReply true)),
       .reqStep 1 (.send .beginPull), .reqStep 1 (.recv (.pullReply true))] ++
      (send1Ok.map (.reqStep 0)) ++
      [.sweepSend 0, .recyclePrefill 0]
    let full : List UuidMultiEv :=
      mid ++
      (send1Ok.map (.reqStep 1)) ++
      (recv1Ok.map (.reqStep 0)) ++
      (recv1Ok.map (.reqStep 1)) ++
      [.sweepSend 1, .sweepRecv 0, .sweepRecv 1]
    (s.run mid).map (·.decodeTable.freeSlots) = some 0 ∧
    (s.run full).map (fun st =>
      (st.decodeTable.freeSlots,
       st.reqs.map (fun t => (t.pipe.reclaimed, t.pipe.recv.published, t.pipe.decodeHbm)))) =
    some (2, [(true, some true, [.kv 0]), (false, some true, [.kv 0])]) := by
  decide

/-- Standalone `reqStep` calls for `.notifyForRead`, `.send .publish`, and
`.recv .publish` are disabled so tables and pipelines stay synchronized. -/
theorem trace_uuidMulti_rejects_standalone_notify_and_publish :
    let cfg : UuidTable.Config := { numLayers := 1, numSlots := 1, numUuids := 1 }
    let s := UuidMulti.sys cfg
    (s.run [.startRead 10 0, .reqStep 0 .notifyForRead]).isNone = true ∧
    (s.run [.startRead 10 0, .reqStep 0 (.send .publish)]).isNone = true ∧
    (s.run [.startRead 10 0, .reqStep 0 (.recv .publish)]).isNone = true := by
  decide

/-- Backpressure under `freeSlots = 0` rejects a new `startRead` into
`failedRecving` without growing `reqs`, and `.recycleAll` runs once both sides
have settled and been swept. -/
theorem trace_uuidMulti_slot_exhaustion_and_recycleAll :
    let cfg : UuidTable.Config := { numLayers := 1, numSlots := 1, numUuids := 2 }
    let s := UuidMulti.sys cfg
    let saturated : List UuidMultiEv :=
      [.startRead 10 0, .startRead 99 1]
    let full : List UuidMultiEv :=
      saturated ++
      [.notifyForRead 0,
       .reqStep 0 (.send .beginPull),
       .reqStep 0 (.recv (.pullReply true))] ++
      (send1Ok.map (.reqStep 0)) ++
      (recv1Ok.map (.reqStep 0)) ++
      [.sweepSend 0, .sweepRecv 0, .recycleAll 0]
    (s.run saturated).map (fun st =>
      (st.decodeTable.freeSlots, st.decodeTable.failedRecving, st.reqs.length)) =
    some (0, [99], 1) ∧
    (s.run full).map (fun st =>
      (st.decodeTable.freeSlots,
       st.decodeTable.doneRecving,
       st.prefillTable.doneSending,
       st.reqs.map (fun t => (t.pipe.reclaimed, t.pipe.decodeHbm)))) =
    some (1, [10], [10], [(true, [.kv 0])]) := by
  exact ⟨by decide, rfl⟩

/-- Slot exhaustion during inline retirement: request 10 settles on `uuid = 0`
(returning its staging slot), request 20 claims that slot on `uuid = 1`, and a
subsequent `startRead 99 0` retires request 10 inline into `failedRecving` while
clearing `recvTable[0]` and rejecting `99` without growing `reqs`. -/
theorem trace_uuidMulti_inline_retire_on_slot_exhaustion :
    let cfg : UuidTable.Config := { numLayers := 1, numSlots := 1, numUuids := 2 }
    let s := UuidMulti.sys cfg
    let evs : List UuidMultiEv :=
      [.startRead 10 0,
       .reqStep 0 (.recv .cancel),
       .reqStep 0 (.recv (.pullReply false)),
       .startRead 20 1,
       .startRead 99 0]
    (s.run evs).map (fun st =>
      (st.decodeTable.freeSlots,
       (st.decodeTable.recvTable[0]?.join).isNone,
       st.decodeTable.failedRecving,
       st.reqs.length,
       st.reqs.map (fun t => (t.reqId, t.recvRetired, t.pipe.recv.published)))) =
    some (0, true, [10, 99], 2, [(10, true, some false), (20, false, none)]) := by
  rfl

end TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

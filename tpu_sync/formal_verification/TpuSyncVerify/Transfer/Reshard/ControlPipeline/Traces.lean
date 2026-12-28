import TpuSyncVerify.Transfer.Reshard.ControlPipeline.CoordPipe
import TpuSyncVerify.Transfer.Reshard.ControlPipeline.WorkerPipe

/-! # `ControlPipeline.Traces`: executable `by decide` traces

Part of `TpuSyncVerify.Transfer.Reshard.ControlPipeline`; the module docstring
and source map live in `ControlPipeline.lean`. -/

namespace TpuSyncVerify.Transfer.Reshard.ControlPipeline

open TpuSyncVerify.Transfer.Reshard

private def winSendOk : List Pipeline.Ev :=
  [.send (.d2hIssue 0 true), .send .execFinish, .send (.d2hDone 0 true),
   .send (.pushDone 0 true), .send .publish]

private def winRecvOk : List Pipeline.Ev :=
  [.recv .pushBegin, .landStream 0, .recv (.onPoolReceived 0),
   .recv (.h2dIssue 0 true), .recv (.h2dReady 0), .recv (.h2dDone 0 true),
   .recv (.pushEnd true), .recv .publish]

/-- Two-window unarmed chain: rejects D2H before arming, rejects
`settleDispatchedRecv` while window 0 holds staging, retries after release, and
completes both windows with `[.kv 0]`. -/
theorem trace_coordPipe_two_window_happy_and_busy_retry :
    let s := CoordPipe.sys [0] [[0], [0]] [0] 1 2 [0] [1]
    let preArm : List CoordPipeEv :=
      [.coordStep (.registerProducer 0), .coordStep .startChainCoordination,
       .coordStep (.startWindowPlan true), .coordStep (.armDstResult 0 .ok)]
    let w0Dispatch : List CoordPipeEv :=
      preArm ++
      [.coordStep .finishWindowArm, .coordStep (.sendSrcResult 0 true),
       .coordStep .finishWindowSend,
       .coordStep (.startWindowPlan true), .coordStep (.armDstResult 0 .refusedBusy)]
    let full : List CoordPipeEv :=
      w0Dispatch ++
      (winSendOk.map (.winStep 0)) ++ (winRecvOk.map (.winStep 0)) ++
      [.coordStep (.settleDispatchedRecv 0), .coordStep .retryBusyArm,
       .coordStep (.armDstResult 0 .ok), .coordStep .finishWindowArm] ++
      (winSendOk.map (.winStep 1)) ++ (winRecvOk.map (.winStep 1)) ++
      [.coordStep (.sendSrcResult 0 true), .coordStep .finishWindowSend]
    s.run (preArm ++ [.winStep 0 (.send (.d2hIssue 0 true))]) = none ∧
    s.run (w0Dispatch ++ [.coordStep (.settleDispatchedRecv 0)]) = none ∧
    (s.run full).map (fun st =>
      (st.coord.transferStatus, st.windows.map (·.dstHbm))) =
    some (.completed, [[.kv 0], [.kv 0]]) := by
  decide

/-- Stage 1 arm failure aborts window 0, leaves `windows[0].armed = false`, and
rejects sender D2H. -/
theorem trace_coordPipe_arm_failure_keeps_unarmed :
    let s := CoordPipe.sys [0] [[0]] [0] 1 2 [0] [1]
    let tr : List CoordPipeEv :=
      [.coordStep (.registerProducer 0), .coordStep .startChainCoordination,
       .coordStep (.startWindowPlan true), .coordStep (.armDstResult 0 .failed),
       .coordStep .finishWindowArm]
    (s.run tr).map (fun st =>
      (st.coord.transferStatus, st.windows.map (·.armed))) =
    some (.failed, [false]) ∧
    s.run (tr ++ [.winStep 0 (.send (.d2hIssue 0 true))]) = none := by
  decide

/-- Two-window happy path on both `sysRestricted` and `sysWaitOpen`: `done`
fires only after both windows publish `some true`, leaving both with `[.kv 0]`. -/
theorem trace_workerPipe_two_window_happy :
    let mid : List WorkerPipeEv :=
      [.registerWindow 0, .registerWindow 1] ++
      (winSendOk.map (.winStep 0)) ++ (winRecvOk.map (.winStep 0)) ++
      [.settleWindow 0 true, .poll false]
    let full : List WorkerPipeEv :=
      mid ++
      (winSendOk.map (.winStep 1)) ++ (winRecvOk.map (.winStep 1)) ++
      [.settleWindow 1 true, .poll false]
    ((WorkerPipe.sysRestricted 2 [0] [1]).run mid).map (·.worker.doneReports) = some 0 ∧
    ((WorkerPipe.sysRestricted 2 [0] [1]).run full).map (fun st =>
      (st.worker.doneReports, st.windows.map (·.dstHbm))) = some (1, [[.kv 0], [.kv 0]]) ∧
    ((WorkerPipe.sysWaitOpen 2 [0] [1]).run full).map (fun st =>
      (st.worker.doneReports, st.windows.map (·.dstHbm))) = some (1, [[.kv 0], [.kv 0]]) := by
  decide

/-- A5b window across `WorkerPipe`: shipping `sysShipping` emits `done` after
failure while window 0 still holds `[.junk]`; `sysRestricted` rejects the
sweep and `sysWaitOpen` suppresses the false `done`. -/
theorem trace_workerPipe_a5b_shipping_reports_done_with_junk_window :
    let tr : List WorkerPipeEv :=
      [.registerWindow 0, .winStep 0 (.recv .cancel), .winStep 0 (.recv .publish),
       .settleWindow 0 false, .poll false,
       .registerWindow 1, .beginOp 1, .latchDrain 1 true,
       .poll true] ++
      (winSendOk.map (.winStep 1)) ++ (winRecvOk.map (.winStep 1)) ++
      [.settleWindow 1 true, .poll false]
    ((WorkerPipe.sysShipping 2 [0] [1]).run tr).map (fun st =>
      (st.worker.doneReports, st.worker.failReports, st.windows.map (·.dstHbm))) =
    some (1, 1, [[.junk], [.kv 0]]) ∧
    (WorkerPipe.sysRestricted 2 [0] [1]).run tr = none ∧
    ((WorkerPipe.sysWaitOpen 2 [0] [1]).run tr).map (fun st =>
      (st.worker.doneReports, st.worker.failReports)) = some (0, 1) := by
  decide

/-- A5c window across `WorkerPipe`: mid-poll `EndOp` on an unanchored chain lets
`sysShipping` emit `done` after stall while window 0 holds `[.junk]`;
`sysRestricted` rejects it and `sysWaitOpen` suppresses the false `done`. -/
theorem trace_workerPipe_a5c_midSettle_waitOpen_safe :
    let tr : List WorkerPipeEv :=
      [.registerWindow 1, .beginOp 1, .latchDrain 1 true] ++
      (winSendOk.map (.winStep 1)) ++ (winRecvOk.map (.winStep 1)) ++
      [.pollMidSettle true [1], .poll false]
    ((WorkerPipe.sysShipping 2 [0] [1]).run tr).map (fun st =>
      (st.worker.doneReports, st.worker.failReports, st.windows.map (·.dstHbm))) =
    some (1, 1, [[.junk], [.kv 0]]) ∧
    (WorkerPipe.sysRestricted 2 [0] [1]).run tr = none ∧
    ((WorkerPipe.sysWaitOpen 2 [0] [1]).run tr).map (fun st =>
      (st.worker.doneReports, st.worker.failReports)) = some (0, 1) := by
  decide

end TpuSyncVerify.Transfer.Reshard.ControlPipeline

import TpuSyncVerify.Transfer.EndToEnd.Coupled
import TpuSyncVerify.Transfer.PrefillDecode.MultiRequest

/-!
# End-to-end `poll_stats()` composition for prefill-to-decode transfer

Instantiates `EndToEnd.Coupled` over `Transfer.PrefillDecode.Pipeline`,
reusing both `Pipeline` and `Caller` unchanged.
-/

namespace TpuSyncVerify.Transfer.EndToEnd.PrefillDecode

open TpuSyncVerify.Transfer
open TpuSyncVerify.Transfer.PrefillDecode (Pipeline)

/-! ## Publication frame lemmas for `Pipeline.step` -/

private theorem send_endOp_published (s : PrefillDecode.Send) :
    s.endOp.published = s.published := by
  unfold PrefillDecode.Send.endOp; split <;> rfl

private theorem send_trySendNext_published (s : PrefillDecode.Send) :
    s.trySendNext.published = s.published := by
  unfold PrefillDecode.Send.trySendNext; (repeat' split) <;> rfl

private theorem send_step_published_eq {s s' : PrefillDecode.Send} {e : PrefillDecode.Send.Ev}
    (hne : e ≠ .publish) (hs : PrefillDecode.Send.step s e = some s') :
    s'.published = s.published := by
  cases e with
  | publish => exact absurd rfl hne
  | beginPull | d2hBegin | d2hReady =>
    simp [PrefillDecode.Send.step, PrefillDecode.Send.beginPull, PrefillDecode.Send.d2hBegin,
      PrefillDecode.Send.markD2hReady] at hs
    first
      | (obtain ⟨_, rfl⟩ := hs; rfl)
      | (obtain ⟨_, _, _, rfl⟩ := hs; rfl)
  | d2hEnd =>
    simp [PrefillDecode.Send.step, PrefillDecode.Send.d2hEnd] at hs
    rcases hs with ⟨_, rfl⟩; exact send_endOp_published _
  | sendNext =>
    simp [PrefillDecode.Send.step, PrefillDecode.Send.sendNext] at hs
    rcases hs with ⟨_, rfl⟩
    exact (send_endOp_published _).trans (send_trySendNext_published _)
  | h2hIssue =>
    simp [PrefillDecode.Send.step, PrefillDecode.Send.h2hIssue] at hs
    cases h : s.life.beginOp with
    | none => simp [h] at hs; rcases hs with ⟨_, rfl⟩; exact send_endOp_published _
    | some l => simp [h] at hs; rcases hs with ⟨_, rfl⟩; rfl
  | cancel =>
    simp only [PrefillDecode.Send.step, PrefillDecode.Send.cancel, Option.some.injEq] at hs
    subst hs; rfl
  | start | d2hIssue _ | wake _ | h2hDone _ =>
    simp only [PrefillDecode.Send.step, PrefillDecode.Send.start, PrefillDecode.Send.d2hIssue,
      PrefillDecode.Send.wake, PrefillDecode.Send.h2hDone] at hs
    (repeat' split at hs) <;>
      first
        | (simp at hs; subst hs;
           simp [send_endOp_published, send_trySendNext_published, PrefillDecode.Send.finish])
        | cases hs

private theorem recv_step_published_eq {s s' : PrefillDecode.Recv} {e : PrefillDecode.Recv.Ev}
    (hne : e ≠ .publish) (hs : PrefillDecode.Recv.step s e = some s') :
    s'.published = s.published := by
  cases e with
  | publish => exact absurd rfl hne
  | pushBegin | h2dBegin =>
    simp only [PrefillDecode.Recv.step, PrefillDecode.Recv.pushBegin,
      PrefillDecode.Recv.h2dBegin] at hs
    cases h : s.life.beginOp with
    | none => simp [h] at hs
    | some l =>
      simp only [h, Option.map_some] at hs
      (repeat' split at hs) <;> first | (simp at hs; subst hs; rfl) | cases hs
  | cancel =>
    simp only [PrefillDecode.Recv.step, PrefillDecode.Recv.cancel, Option.some.injEq] at hs
    subst hs; rfl
  | pushEnd | pullReply _ | h2dIssue _ | h2dReady | h2dDone _ | netAccount | pollReady =>
    simp only [PrefillDecode.Recv.step, PrefillDecode.Recv.pushEnd, PrefillDecode.Recv.pullReply,
      PrefillDecode.Recv.h2dIssue, PrefillDecode.Recv.h2dReady, PrefillDecode.Recv.h2dDone,
      PrefillDecode.Recv.netAccount, PrefillDecode.Recv.pollReady] at hs
    (repeat' split at hs) <;> first | (simp at hs; subst hs; rfl) | cases hs

private theorem pipelineStep_pubs_frame {r r' : Pipeline} {e : Pipeline.Ev}
    (hS : e ≠ .send .publish) (hR : e ≠ .recv .publish)
    (hs : Pipeline.step r e = some r') :
    r'.send.published = r.send.published ∧ r'.recv.published = r.recv.published := by
  cases e with
  | send e =>
    have hne : e ≠ .publish := fun h => hS (by rw [h])
    simp only [Pipeline.step, Pipeline.sendStep] at hs
    cases e with
    | publish => exact absurd rfl hne
    | d2hReady | h2hDone _ => cases hs
    | beginPull | wake _ =>
      dsimp only [Pipeline.step, Pipeline.sendStep] at hs
      split at hs
      · simp only [Option.map_eq_some_iff] at hs
        obtain ⟨_, hsd, rfl⟩ := hs
        exact ⟨send_step_published_eq hne hsd, rfl⟩
      · cases hs
    | _ =>
      simp only [Option.map_eq_some_iff] at hs
      obtain ⟨_, hsd, rfl⟩ := hs
      exact ⟨send_step_published_eq hne hsd, rfl⟩
  | recv e =>
    have hne : e ≠ .publish := fun h => hR (by rw [h])
    simp only [Pipeline.step, Pipeline.recvStep] at hs
    cases e with
    | publish => exact absurd rfl hne
    | h2dBegin | h2dIssue _ | h2dReady => cases hs
    | pullReply _ =>
      dsimp only [Pipeline.step, Pipeline.recvStep] at hs
      split at hs
      · simp only [Option.map_eq_some_iff] at hs
        obtain ⟨_, hrv, rfl⟩ := hs
        exact ⟨rfl, recv_step_published_eq hne hrv⟩
      · cases hs
    | _ =>
      simp only [Option.map_eq_some_iff] at hs
      obtain ⟨_, hrv, rfl⟩ := hs
      exact ⟨rfl, recv_step_published_eq hne hrv⟩
  | d2hReady l | h2hDone l _ =>
    simp only [Pipeline.step, Pipeline.d2hReady, Pipeline.h2hDone] at hs
    split at hs
    · simp only [Option.map_eq_some_iff] at hs; obtain ⟨_, hsd, hs'⟩ := hs
      (try split at hs') <;> subst hs' <;> exact ⟨send_step_published_eq (by simp) hsd, rfl⟩
    · cases hs
  | h2dBegin l | h2dIssue l _ | h2dReady l =>
    simp only [Pipeline.step, Pipeline.h2dBegin, Pipeline.h2dIssue, Pipeline.h2dReady] at hs
    split at hs
    · simp only [Option.map_eq_some_iff] at hs; obtain ⟨_, hrv, rfl⟩ := hs
      exact ⟨rfl, recv_step_published_eq (by simp) hrv⟩
    · cases hs
  | notifyForRead | pullWait | land _ | reclaim | reseatPrefillStaging | reseatDecodeStaging =>
    simp only [Pipeline.step, Pipeline.notifyForRead, Pipeline.pullWait, Pipeline.land,
      Pipeline.reclaim, Pipeline.reseatPrefillStaging, Pipeline.reseatDecodeStaging] at hs
    (repeat' split at hs) <;> first | (simp at hs; subst hs; exact ⟨rfl, rfl⟩) | cases hs

/-! ## `Coupled` instantiation -/

def ops (n : Nat) : Coupled.PipeOps Pipeline Pipeline.Ev (List PrefillDecode.Cell) where
  init := Pipeline.init n
  step := Pipeline.step
  isSendPublish := fun e => decide (e = .send .publish)
  isRecvPublish := fun e => decide (e = .recv .publish)
  isReclaim := fun e => decide (e = .reclaim)
  isRecycleEv := Pipeline.isRecycleEv
  sendStatusOk := fun r => r.send.life.statusOk
  recvStatusOk := fun r => r.recv.life.statusOk
  sendHasStaging := fun r => r.send.life.hasStaging
  recvHasStaging := fun r => r.recv.life.hasStaging
  sendHbm := fun r => r.prefillHbm
  recvHbm := fun r => r.decodeHbm
  sendStaging := fun r => r.prefillStaging
  recvStaging := fun r => r.decodeStaging
  recycleSendBufs := Pipeline.recyclePrefillBufs
  recycleAllBufs := Pipeline.recycleAllBufs
  corruptBuffers := Pipeline.corruptBuffers

def laws (n : Nat) : Coupled.PipeLaws (ops n) (fun r => Pipeline.Inv r ∧ r.numLayers = n) where
  sendPublished := fun r => r.send.published
  recvPublished := fun r => r.recv.published
  inv_init := ⟨Pipeline.inv_init n, rfl⟩
  sendPub_init := rfl
  recvPub_init := rfl
  step_inv := fun ⟨hi, hn⟩ hs => ⟨Pipeline.step_inv hi hs, (Pipeline.step_numLayers hs).trans hn⟩
  send_pub := by
    intro r r' e hsp hs
    have he : e = .send .publish := of_decide_eq_true hsp
    subst he
    simp only [ops, Pipeline.step, Pipeline.sendStep, PrefillDecode.Send.step,
      PrefillDecode.Send.publish] at hs
    split at hs
    · rename_i h; simp only [Option.map_some, Option.some.injEq] at hs; subst hs
      exact ⟨h.2, rfl, rfl⟩
    · cases hs
  recv_pub := by
    intro r r' e hrp hs
    have he : e = .recv .publish := of_decide_eq_true hrp
    subst he
    simp only [ops, Pipeline.step, Pipeline.recvStep, PrefillDecode.Recv.step,
      PrefillDecode.Recv.publish] at hs
    split at hs
    · rename_i h; simp only [Option.map_some, Option.some.injEq] at hs; subst hs
      exact ⟨h.2, rfl, rfl⟩
    · cases hs
  pubs_frame := fun hsp hrp hs =>
    pipelineStep_pubs_frame (of_decide_eq_false hsp) (of_decide_eq_false hrp) hs
  reclaim_requires_pub := by
    intro r r' e hrc hs
    have he : e = .reclaim := of_decide_eq_true hrc
    subst he
    simp only [ops, Pipeline.step, Pipeline.reclaim] at hs
    split at hs
    · rename_i hg; exact hg.1
    · cases hs
  wroteReleased_false := by
    intro r r' e ⟨hi, _⟩ hs hrec
    simp only [ops, Pipeline.isRecycleEv, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hrec
    have hwf := Pipeline.wroteReleased_eq_false hi hrec.1.1 hrec.1.2 hrec.2 hs
    simp only [Pipeline.wroteReleased, Bool.or_eq_false_iff, Bool.and_eq_false_iff,
      bne_eq_false_iff_eq] at hwf
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro hp; rcases hwf.1.1.1 with h | h
      · cases hr : r.send.published with
        | none => exact absurd hr hp
        | some b => simp [hr] at h
      · exact h
    · intro hs'; rcases hwf.1.1.2 with h | h
      · simp [ops] at hs'; simp [hs'] at h
      · exact h
    · intro hr'; rcases hwf.1.2 with h | h
      · simp [ops] at hr'; simp [hr'] at h
      · exact h
    · intro hp; rcases hwf.2 with h | h
      · cases hr : r.recv.published with
        | none => exact absurd hr hp
        | some b => simp [hr] at h
      · exact h
  recvHbm_quiet := fun ⟨hi, _⟩ hp hs =>
    ⟨Pipeline.decodeHbm_quiet hi hp hs, Pipeline.step_published_ne_none hs hp⟩
  inv_recycleSend := fun ⟨hi, hn⟩ hst hpub =>
    ⟨⟨hi.recyclePrefillBufs ⟨hst, hpub⟩, hn⟩, rfl, rfl, rfl⟩
  inv_recycleAll := fun ⟨hi, hn⟩ hstS hstR hpubS hpubR =>
    ⟨⟨hi.recycleAllBufs ⟨hstS, hstR, hpubS, hpubR⟩, hn⟩, rfl, rfl, rfl⟩
  can_handoff := by
    intro r ⟨hi, _⟩
    obtain ⟨evs, r', hr, h1, h2, h3, h4⟩ := Pipeline.inv_can_handoff n hi
    exact ⟨evs, r', hr, h1, h2, h3, h4⟩

abbrev Req := Coupled.Req Pipeline
abbrev State := Coupled.State Pipeline
abbrev Ev := Coupled.Ev Pipeline.Ev
abbrev Ev.recyclePrefill : Nat → Ev := Coupled.Ev.recycleSend

abbrev step (cfg : Caller.Cfg) (n : Nat) := Coupled.step (ops n) cfg
abbrev init (n : Nat) := Coupled.init (ops n)
abbrev sys (cfg : Caller.Cfg) (n : Nat) := Coupled.sys (ops n) cfg

/-! ## Headline end-to-end theorems -/

/-- **End-to-end decoding data integrity:** for any contract-abiding connector,
whenever request `idx` is promoted to `.decoding` by the serving engine, its
`decodeHbm` holds `Pipeline.good n`. -/
theorem endToEnd_decoding_data_correct {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {n : Nat} {st : State} {idx : Nat} {req : Req}
    (h : (sys cfg n).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding) :
    req.pipe.decodeHbm = Pipeline.good n := by
  obtain ⟨⟨hi, hn⟩, hpub⟩ := Coupled.decoding_recvPub (laws n) hc h hreq hdec
  rw [← hn]; exact (Pipeline.inv_safe hi).1 hpub

/-- **End-to-end decoding attention safety:** once request `idx` enters `.decoding`,
its `decodeHbm` remains `Pipeline.good n` across every subsequent coupled
transition sequence `evs` (including concurrent requests and recycling). -/
theorem endToEnd_decoding_attention_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {n : Nat} {st st' : State} {idx : Nat} {req : Req}
    (h : (sys cfg n).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding)
    (evs : List Ev)
    (hr : (sys cfg n).runFrom st evs = some st') :
    ∃ req', st'.reqs[idx]? = some req' ∧ req'.pipe.decodeHbm = Pipeline.good n := by
  obtain ⟨req', hreq', hd⟩ := Coupled.decoding_recvHbm_quiet (laws n) hc h hreq hdec evs hr
  exact ⟨req', hreq', hd.trans (endToEnd_decoding_data_correct hc h hreq hdec)⟩

/-- **End-to-end HBM safety:** for any contract-abiding connector and any
reachable state, releasing producer/consumer HBM on the caller implies the
underlying D2H/H2D counters are fully drained, `Caller.Safe` holds, and no
transfer step can trigger `coupledWroteReleased`. -/
theorem endToEnd_hbm_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {n : Nat} {st : State} {idx : Nat} {req : Req}
    (h : (sys cfg n).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    (req.caller.pHeld = false →
      req.pipe.send.d2hPending = false ∧ req.pipe.send.d2hRetired = req.pipe.send.d2hIssued) ∧
    (req.caller.dHeld = false →
      req.pipe.recv.pending = 0 ∧ req.pipe.recv.retired = req.pipe.recv.issued) ∧
    Caller.Safe req.caller ∧
    (∀ e req', Coupled.reqStepFn (ops n) cfg req e = some req' →
      (!Pipeline.isRecycleEv e &&
        Coupled.coupledWroteReleased (ops n) req.pipe req'.pipe req.caller) = false) := by
  obtain ⟨⟨hi, _⟩, hp, hd, hsafe, hwr⟩ := Coupled.hbm_safe (laws n) hc h hreq
  have hps := Pipeline.inv_safe hi
  exact ⟨fun hF => hps.2.2.1 (hp hF), fun hF => hps.2.1 (hd hF), hsafe, hwr⟩

/-- **End-to-end leak-free progress:** for any contract-abiding connector, from
any reachable state and any request `idx`, a finite coupled trace drains both
sessions to `hasStaging = false`, publishes both outcomes, and runs at most two
caller-local events so `pHeld = false`, `dHeld = false`, `leakP = false`,
`leakD = false`, and both `Ev.recyclePrefill idx` and `.nextRequest idx` are
enabled. -/
theorem endToEnd_progress {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {n : Nat} {st : State} {idx : Nat} {req : Req}
    (h : (sys cfg n).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    ∃ evs st' req',
      (sys cfg n).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some req' ∧
      req'.pipe.send.life.hasStaging = false ∧
      req'.pipe.recv.life.hasStaging = false ∧
      req'.caller.pHeld = false ∧
      req'.caller.dHeld = false ∧
      Caller.leakP req'.caller = false ∧
      Caller.leakD req'.caller = false ∧
      (step cfg n st' (Ev.recyclePrefill idx)).isSome = true ∧
      (step cfg n st' (.nextRequest idx)).isSome = true :=
  Coupled.progress (laws n) hc h hreq

/-! ## Concrete coupled traces -/

private def prod1 : List Pipeline.Ev :=
  [.send .beginPull, .send .start, .send .d2hBegin, .send (.d2hIssue true), .d2hReady 0,
   .send .d2hEnd, .send (.wake true), .send .h2hIssue, .send .sendNext, .h2hDone 0 true,
   .send .publish]

private def cons1 : List Pipeline.Ev :=
  [.recv (.pullReply true), .recv .pushBegin, .land 0, .h2dBegin 0,
   .h2dIssue 0 true, .recv .netAccount, .recv .pushEnd, .h2dReady 0,
   .recv (.h2dDone true), .recv .publish]

/-- Happy path with shipping `connectorTwoChannel`: publishes, promotes to
`.decoding` with `[.kv 0]`, finishes, and recycles to spawn request 1. -/
theorem trace_twoChannel_happy_and_recycle :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    ((sys cfg 1).run
      ((prod1.map (.reqStep 0)) ++
       (cons1.map (.reqStep 0)) ++
       [.callerPromote 0, .callerFinish 0, .nextRequest 0])).map
      (fun st => st.reqs.map (fun r => (r.caller.pHeld, r.caller.dHeld, r.pipe.decodeHbm))) =
    some [(false, false, [.kv 0]), (true, true, [.junk])] := by
  decide

/-- Mutant `connectorDropFailed`: failed send drops `failed_recving`, leaking
producer HBM (`leakP = true`) and blocking `.reclaim`, `Ev.recyclePrefill 0`, and
`.nextRequest 0`. -/
theorem trace_connectorDropFailed_leaks_hbm_blocks_nextRequest :
    let cfg : Caller.Cfg := ⟨Caller.connectorDropFailed, .fail⟩
    let failEvs : List Ev := [.reqStep 0 (.send .cancel), .reqStep 0 (.send .publish)]
    ((sys cfg 1).run failEvs).map
      (fun st => st.reqs.map (fun r => (Caller.leakP r.caller, r.caller.pHeld, r.pipe.send.published))) =
    some [(true, true, some false)] ∧
    (sys cfg 1).run (failEvs ++ [.reqStep 0 .reclaim]) = none ∧
    (sys cfg 1).run (failEvs ++ [Ev.recyclePrefill 0]) = none ∧
    (sys cfg 1).run (failEvs ++ [.nextRequest 0]) = none := by
  decide

/-- Mutant `connectorNaive`: failed receive reports `finished_recving` without
`loadError`, letting the scheduler promote request 0 to `.decoding` with
unwritten HBM (`[.junk]`). -/
theorem trace_connectorNaive_decodes_blank_hbm :
    let cfg : Caller.Cfg := ⟨Caller.connectorNaive, .recompute⟩
    ((sys cfg 1).run
      [.reqStep 0 (.recv .cancel), .reqStep 0 (.recv (.pullReply false)),
       .reqStep 0 (.recv .publish), .callerPromote 0]).map
      (fun st => st.reqs.map (fun r =>
        (r.caller.dStatus, Caller.decodesUnwritten r.caller, r.pipe.decodeHbm))) =
    some [(.decoding, true, [.junk])] := by
  decide

/-- Overlapped recycle: `Ev.recyclePrefill 0` spawns request 1 after send
publication while request 0's receive is still pending and later promotes to
`.decoding` with `[.kv 0]`. -/
theorem trace_overlapped_recyclePrefill :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    ((sys cfg 1).run
      ((prod1.map (.reqStep 0)) ++
       [Ev.recyclePrefill 0] ++
       (cons1.map (.reqStep 0)) ++
       [.callerPromote 0])).map
      (fun st => st.reqs.map (fun r =>
        (r.pipe.reclaimed, r.caller.pHeld, r.caller.dStatus, r.pipe.decodeHbm))) =
    some [(true, false, .decoding, [.kv 0]), (false, true, .waitingRemoteKv, [.junk])] := by
  decide

/-- Shipping `connectorTwoChannel` under `.recompute`: failed receive promotes
to `.recomputing`, releases `dHeld` with `Caller.violates = false`, and enables
`.nextRequest 0`. -/
theorem trace_twoChannel_failed_recv_recomputes_and_recycles :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    let evs : List Ev :=
      (prod1.map (.reqStep 0)) ++
      [.reqStep 0 (.recv .cancel), .reqStep 0 (.recv (.pullReply false)),
       .reqStep 0 (.recv .publish), .callerPromote 0]
    ((sys cfg 1).run evs).map
      (fun st => st.reqs.map (fun r =>
        (r.caller.dStatus, r.caller.dHeld, Caller.violates r.caller))) =
    some [(.recomputing, false, false)] ∧
    ((sys cfg 1).run (evs ++ [.nextRequest 0])).isSome = true := by
  decide

end TpuSyncVerify.Transfer.EndToEnd.PrefillDecode

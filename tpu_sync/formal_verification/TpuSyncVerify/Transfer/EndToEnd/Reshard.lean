import TpuSyncVerify.Transfer.EndToEnd.Coupled
import TpuSyncVerify.Transfer.Reshard.MultiRequest

/-!
# End-to-end `poll_stats()` composition for pool resharding

Instantiates `EndToEnd.Coupled` over `Transfer.Reshard.Pipeline` for both
post-Stage-1 armed (`sys`) and pre-Phase-1 unarmed (`sysUnarmed`) transfers,
reusing both `Pipeline` and `Caller` unchanged.
-/

namespace TpuSyncVerify.Transfer.EndToEnd.Reshard

open TpuSyncVerify.Transfer
open TpuSyncVerify.Transfer.Reshard (Pipeline)

/-! ## Publication frame lemmas for `Pipeline.step` -/

private theorem recordPushCompletion_published (ok : Bool) (s : Reshard.Send) :
    (Reshard.Send.recordPushCompletion ok s).published = s.published := by
  unfold Reshard.Send.recordPushCompletion; (repeat' split) <;> rfl

private theorem launchEligible_published (s : Reshard.Recv) :
    s.launchEligible.published = s.published := by
  unfold Reshard.Recv.launchEligible; (repeat' split) <;> rfl

private theorem sendStep_pubs_frame {r r' : Pipeline} {e : Reshard.Send.Ev}
    (hne : e ≠ .publish) (hs : Pipeline.step r (.send e) = some r') :
    r'.send.published = r.send.published ∧ r'.recv.published = r.recv.published := by
  cases e with
  | publish => exact absurd rfl hne
  | cancel =>
    simp only [Pipeline.step, Pipeline.sendStep, Option.map_eq_some_iff] at hs
    obtain ⟨snd, hsd, rfl⟩ := hs
    simp only [Reshard.Send.step, Reshard.Send.cancel, Option.some.injEq] at hsd
    subst hsd; exact ⟨rfl, rfl⟩
  | startFail | d2hIssue _ _ | execFinish | d2hDone _ _ | pushDone _ _ =>
    simp only [Pipeline.step, Pipeline.sendStep] at hs
    first
      | (simp only [Option.map_eq_some_iff] at hs; obtain ⟨snd, hsd, hs'⟩ := hs;
         simp only [Reshard.Send.step, Reshard.Send.startFail,
           Reshard.Send.execFinish, Reshard.Send.d2hDone, Reshard.Send.pushDone] at hsd;
         (repeat' split at hsd) <;>
           first
             | (simp at hsd; subst hsd; (try split at hs') <;> subst hs' <;>
                exact ⟨by first | rfl | exact recordPushCompletion_published _ _, rfl⟩)
             | cases hsd)
      | (split at hs <;> first
          | cases hs
          | (simp only [Option.map_eq_some_iff] at hs; obtain ⟨snd, hsd, hs'⟩ := hs;
             simp only [Reshard.Send.step, Reshard.Send.d2hIssue] at hsd;
             (repeat' split at hsd) <;>
               first
                 | (simp at hsd; subst hsd; subst hs';
                    exact ⟨by first | rfl | exact recordPushCompletion_published _ _, rfl⟩)
                 | cases hsd))

private theorem recvStep_pubs_frame {r r' : Pipeline} {e : Reshard.Recv.Ev}
    (hne : e ≠ .publish) (hs : Pipeline.step r (.recv e) = some r') :
    r'.send.published = r.send.published ∧ r'.recv.published = r.recv.published := by
  cases e with
  | publish => exact absurd rfl hne
  | pushBegin =>
    simp only [Pipeline.step, Pipeline.recvStep] at hs
    split at hs
    · simp only [Option.map_eq_some_iff] at hs
      obtain ⟨rcv, hrv, rfl⟩ := hs
      simp only [Reshard.Recv.step, Reshard.Recv.pushBegin] at hrv
      cases h : r.recv.life.beginOp with
      | none => simp [h] at hrv
      | some l => simp [h] at hrv; subst hrv; exact ⟨rfl, rfl⟩
    · cases hs
  | cancel =>
    simp only [Pipeline.step, Pipeline.recvStep, Option.map_eq_some_iff] at hs
    obtain ⟨rcv, hrv, rfl⟩ := hs
    simp only [Reshard.Recv.step, Reshard.Recv.cancel, Option.some.injEq] at hrv
    subst hrv; exact ⟨rfl, rfl⟩
  | pushEnd _ | onPoolReceived _ | h2dIssue _ _ | h2dReady _ | h2dDone _ _ =>
    simp only [Pipeline.step, Pipeline.recvStep] at hs
    (try (split at hs <;> (try cases hs)))
    simp only [Option.map_eq_some_iff] at hs
    obtain ⟨rcv, hrv, hs'⟩ := hs
    simp only [Reshard.Recv.step, Reshard.Recv.pushEnd, Reshard.Recv.onPoolReceived,
      Reshard.Recv.h2dIssue, Reshard.Recv.h2dReady, Reshard.Recv.h2dDone] at hrv
    (repeat' split at hrv) <;>
      first
        | (simp at hrv; subst hrv; (try split at hs') <;> subst hs' <;>
           exact ⟨rfl, by first | rfl | exact launchEligible_published _⟩)
        | cases hrv

private theorem pipelineStep_pubs_frame {r r' : Pipeline} {e : Pipeline.Ev}
    (hS : e ≠ .send .publish) (hR : e ≠ .recv .publish)
    (hs : Pipeline.step r e = some r') :
    r'.send.published = r.send.published ∧ r'.recv.published = r.recv.published := by
  cases e with
  | send e => exact sendStep_pubs_frame (fun h => hS (by rw [h])) hs
  | recv e => exact recvStep_pubs_frame (fun h => hR (by rw [h])) hs
  | armRecv | landStream _ | reclaim | reseatSrcStaging | reseatDstStaging =>
    simp only [Pipeline.step, Pipeline.armRecv, Pipeline.landStream,
      Pipeline.reclaim, Pipeline.reseatSrcStaging, Pipeline.reseatDstStaging] at hs
    (repeat' split at hs) <;> first | (simp at hs; subst hs; exact ⟨rfl, rfl⟩) | cases hs

/-! ## `Coupled` instantiation -/

def ops (ranks peerCounts : List Nat) (startArmed : Bool := true) :
    Coupled.PipeOps Pipeline Pipeline.Ev (List Reshard.Cell) where
  init := if startArmed then Pipeline.init ranks peerCounts
          else Pipeline.initUnarmed ranks peerCounts
  step := Pipeline.step
  isSendPublish := fun e => decide (e = .send .publish)
  isRecvPublish := fun e => decide (e = .recv .publish)
  isReclaim := fun e => decide (e = .reclaim)
  isRecycleEv := Pipeline.isRecycleEv
  sendStatusOk := fun r => r.send.life.statusOk
  recvStatusOk := fun r => r.recv.life.statusOk
  sendHasStaging := fun r => r.send.life.hasStaging
  recvHasStaging := fun r => r.recv.life.hasStaging
  sendHbm := fun r => r.srcHbm
  recvHbm := fun r => r.dstHbm
  sendStaging := fun r => r.srcStaging
  recvStaging := fun r => r.dstStaging
  recycleSendBufs := Pipeline.recycleSrcBufs
  recycleAllBufs := Pipeline.recycleAllBufs
  corruptBuffers := Pipeline.corruptBuffers

def laws {ranks peerCounts : List Nat} (startArmed : Bool)
    (hvalid : Pipeline.validConfig ranks peerCounts = true) :
    Coupled.PipeLaws (ops ranks peerCounts startArmed)
      (fun r => Pipeline.Inv r ∧ r.numPools = ranks.length) where
  sendPublished := fun r => r.send.published
  recvPublished := fun r => r.recv.published
  inv_init := Pipeline.inv_freshPipeline startArmed hvalid
  sendPub_init := by cases startArmed <;> rfl
  recvPub_init := by cases startArmed <;> rfl
  step_inv := fun ⟨hi, hn⟩ hs => ⟨Pipeline.step_inv hi hs, (Pipeline.step_numPools hs).trans hn⟩
  send_pub := by
    intro r r' e hsp hs
    have he : e = .send .publish := of_decide_eq_true hsp
    subst he
    simp only [ops, Pipeline.step, Pipeline.sendStep, Reshard.Send.step,
      Reshard.Send.publish] at hs
    split at hs
    · rename_i h; simp only [Option.map_some, Option.some.injEq] at hs; subst hs
      exact ⟨h.2, rfl, rfl⟩
    · cases hs
  recv_pub := by
    intro r r' e hrp hs
    have he : e = .recv .publish := of_decide_eq_true hrp
    subst he
    simp only [ops, Pipeline.step, Pipeline.recvStep, Reshard.Recv.step,
      Reshard.Recv.publish] at hs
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
    let hq := Pipeline.dstHbm_quiet hi hp hs
    ⟨hq.1, by rw [hq.2.1]; exact hp⟩
  inv_recycleSend := fun ⟨hi, hn⟩ hst hpub =>
    ⟨⟨hi.recycleSrcBufs ⟨hst, hpub⟩, hn⟩, rfl, rfl, rfl⟩
  inv_recycleAll := fun ⟨hi, hn⟩ hstS hstR hpubS hpubR =>
    ⟨⟨hi.recycleAllBufs ⟨hstS, hstR, hpubS, hpubR⟩, hn⟩, rfl, rfl, rfl⟩
  can_handoff := by
    intro r ⟨hi, _⟩
    let pSys : System Pipeline Pipeline.Ev :=
      ⟨(ops ranks peerCounts startArmed).init, Pipeline.step⟩
    obtain ⟨evs₁, r₁, hr₁, hsd, hrd, hstS, hstR⟩ := Pipeline.can_settle_of_inv pSys rfl hi
    obtain ⟨evs₂, r', hr₂, hhand⟩ := Pipeline.settled_can_handoff pSys rfl hsd hrd hstS hstR
    exact ⟨evs₁ ++ evs₂, r', pSys.runFrom_append evs₁ evs₂ hr₁ hr₂,
      hhand.1, hhand.2.1, hhand.2.2.1, hhand.2.2.2⟩

abbrev Req := Coupled.Req Pipeline
abbrev State := Coupled.State Pipeline
abbrev Ev := Coupled.Ev Pipeline.Ev
abbrev Ev.recycleSrc : Nat → Ev := Coupled.Ev.recycleSend

abbrev step (cfg : Caller.Cfg) (ranks peerCounts : List Nat) (startArmed : Bool := true) :=
  Coupled.step (ops ranks peerCounts startArmed) cfg
abbrev sys (cfg : Caller.Cfg) (ranks peerCounts : List Nat) :=
  Coupled.sys (ops ranks peerCounts true) cfg
abbrev sysUnarmed (cfg : Caller.Cfg) (ranks peerCounts : List Nat) :=
  Coupled.sys (ops ranks peerCounts false) cfg

/-! ## Headline end-to-end theorems (armed and unarmed) -/

/-- **Armed decoding data integrity:** whenever transfer `idx` is promoted to
`.decoding`, its `dstHbm` holds `Pipeline.good ranks.length`. -/
theorem endToEnd_decoding_data_correct {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : State} {idx : Nat} {req : Req}
    (h : (sys cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding) :
    req.pipe.dstHbm = Pipeline.good ranks.length := by
  obtain ⟨⟨hi, hn⟩, hpub⟩ := Coupled.decoding_recvPub (laws true hvalid) hc h hreq hdec
  rw [← hn]; exact (Pipeline.inv_safe hi).1 hpub

/-- **Unarmed decoding data integrity:** same guarantee when transfers start unarmed. -/
theorem endToEnd_unarmed_decoding_data_correct {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : State} {idx : Nat} {req : Req}
    (h : (sysUnarmed cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding) :
    req.pipe.dstHbm = Pipeline.good ranks.length := by
  obtain ⟨⟨hi, hn⟩, hpub⟩ := Coupled.decoding_recvPub (laws false hvalid) hc h hreq hdec
  rw [← hn]; exact (Pipeline.inv_safe hi).1 hpub

/-- **Armed decoding attention safety:** once transfer `idx` enters `.decoding`, its
`dstHbm` remains `Pipeline.good ranks.length` across all subsequent transitions. -/
theorem endToEnd_decoding_attention_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st st' : State} {idx : Nat} {req : Req}
    (h : (sys cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding)
    (evs : List Ev)
    (hr : (sys cfg ranks peerCounts).runFrom st evs = some st') :
    ∃ req', st'.reqs[idx]? = some req' ∧ req'.pipe.dstHbm = Pipeline.good ranks.length := by
  obtain ⟨req', hreq', hd⟩ :=
    Coupled.decoding_recvHbm_quiet (laws true hvalid) hc h hreq hdec evs hr
  exact ⟨req', hreq', hd.trans (endToEnd_decoding_data_correct hc hvalid h hreq hdec)⟩

/-- **Unarmed decoding attention safety:** same post-promotion invariance for unarmed transfers. -/
theorem endToEnd_unarmed_decoding_attention_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st st' : State} {idx : Nat} {req : Req}
    (h : (sysUnarmed cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding)
    (evs : List Ev)
    (hr : (sysUnarmed cfg ranks peerCounts).runFrom st evs = some st') :
    ∃ req', st'.reqs[idx]? = some req' ∧ req'.pipe.dstHbm = Pipeline.good ranks.length := by
  obtain ⟨req', hreq', hd⟩ :=
    Coupled.decoding_recvHbm_quiet (laws false hvalid) hc h hreq hdec evs hr
  exact ⟨req', hreq', hd.trans (endToEnd_unarmed_decoding_data_correct hc hvalid h hreq hdec)⟩

/-- **Armed HBM safety:** releasing source/destination HBM on the caller
implies sender and receiver ops are fully drained, `Caller.Safe` holds, and no
transfer step triggers `coupledWroteReleased`. -/
theorem endToEnd_hbm_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : State} {idx : Nat} {req : Req}
    (h : (sys cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    (req.caller.pHeld = false →
      req.pipe.send.execActive = false ∧ Reshard.Send.poolOps req.pipe.send.pools = 0) ∧
    (req.caller.dHeld = false →
      Reshard.Recv.poolOps req.pipe.recv.pools = 0) ∧
    Caller.Safe req.caller ∧
    (∀ e req', Coupled.reqStepFn (ops ranks peerCounts true) cfg req e = some req' →
      (!Pipeline.isRecycleEv e &&
        Coupled.coupledWroteReleased (ops ranks peerCounts true) req.pipe req'.pipe req.caller) =
      false) := by
  obtain ⟨⟨hi, _⟩, hp, hd, hsafe, hwr⟩ := Coupled.hbm_safe (laws true hvalid) hc h hreq
  have hps := Pipeline.inv_safe hi
  exact ⟨fun hF => hps.2.2.2.1.1 (hp hF), fun hF => hps.2.2.1 (hd hF), hsafe, hwr⟩

/-- **Unarmed HBM safety:** same HBM safety guarantee for unarmed transfers. -/
theorem endToEnd_unarmed_hbm_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : State} {idx : Nat} {req : Req}
    (h : (sysUnarmed cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    (req.caller.pHeld = false →
      req.pipe.send.execActive = false ∧ Reshard.Send.poolOps req.pipe.send.pools = 0) ∧
    (req.caller.dHeld = false →
      Reshard.Recv.poolOps req.pipe.recv.pools = 0) ∧
    Caller.Safe req.caller ∧
    (∀ e req', Coupled.reqStepFn (ops ranks peerCounts false) cfg req e = some req' →
      (!Pipeline.isRecycleEv e &&
        Coupled.coupledWroteReleased (ops ranks peerCounts false) req.pipe req'.pipe req.caller) =
      false) := by
  obtain ⟨⟨hi, _⟩, hp, hd, hsafe, hwr⟩ := Coupled.hbm_safe (laws false hvalid) hc h hreq
  have hps := Pipeline.inv_safe hi
  exact ⟨fun hF => hps.2.2.2.1.1 (hp hF), fun hF => hps.2.2.1 (hd hF), hsafe, hwr⟩

/-- **Armed leak-free progress:** from any reachable state and any transfer `idx`, a
finite coupled trace settles both sessions, releases both staging leases,
releases `pHeld` and `dHeld`, avoids `leakP` and `leakD`, and enables
`Ev.recycleSrc idx` and `.nextRequest idx`. -/
theorem endToEnd_progress {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : State} {idx : Nat} {req : Req}
    (h : (sys cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    ∃ evs st' req',
      (sys cfg ranks peerCounts).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some req' ∧
      req'.pipe.send.life.hasStaging = false ∧
      req'.pipe.recv.life.hasStaging = false ∧
      req'.caller.pHeld = false ∧
      req'.caller.dHeld = false ∧
      Caller.leakP req'.caller = false ∧
      Caller.leakD req'.caller = false ∧
      (step cfg ranks peerCounts true st' (Ev.recycleSrc idx)).isSome = true ∧
      (step cfg ranks peerCounts true st' (.nextRequest idx)).isSome = true :=
  Coupled.progress (laws true hvalid) hc h hreq

/-- **Unarmed leak-free progress:** same progress guarantee for unarmed transfers. -/
theorem endToEnd_unarmed_progress {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {ranks peerCounts : List Nat} (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : State} {idx : Nat} {req : Req}
    (h : (sysUnarmed cfg ranks peerCounts).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    ∃ evs st' req',
      (sysUnarmed cfg ranks peerCounts).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some req' ∧
      req'.pipe.send.life.hasStaging = false ∧
      req'.pipe.recv.life.hasStaging = false ∧
      req'.caller.pHeld = false ∧
      req'.caller.dHeld = false ∧
      Caller.leakP req'.caller = false ∧
      Caller.leakD req'.caller = false ∧
      (step cfg ranks peerCounts false st' (Ev.recycleSrc idx)).isSome = true ∧
      (step cfg ranks peerCounts false st' (.nextRequest idx)).isSome = true :=
  Coupled.progress (laws false hvalid) hc h hreq

/-! ## Concrete coupled traces -/

private def send1 : List Pipeline.Ev :=
  [.send (.d2hIssue 0 true), .send .execFinish, .send (.d2hDone 0 true),
   .send (.pushDone 0 true), .send .publish]

private def recv1 : List Pipeline.Ev :=
  [.recv .pushBegin, .landStream 0, .recv (.onPoolReceived 0),
   .recv (.h2dIssue 0 true), .recv (.h2dReady 0), .recv (.h2dDone 0 true),
   .recv (.pushEnd true), .recv .publish]

/-- Happy path with shipping `connectorTwoChannel`: publishes, promotes to
`.decoding` with `[.kv 0]`, finishes, and recycles to spawn transfer 1. -/
theorem trace_twoChannel_happy_and_recycle :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    ((sys cfg [0] [1]).run
      ((send1.map (.reqStep 0)) ++
       (recv1.map (.reqStep 0)) ++
       [.callerPromote 0, .callerFinish 0, .nextRequest 0])).map
      (fun st => st.reqs.map (fun r => (r.caller.pHeld, r.caller.dHeld, r.pipe.dstHbm))) =
    some [(false, false, [.kv 0]), (true, true, [.junk])] := by
  decide

/-- Mutant `connectorDropFailed`: failed send drops `failed_recving`, leaking
source HBM (`leakP = true`) and blocking `.reclaim`, `Ev.recycleSrc 0`, and
`.nextRequest 0`. -/
theorem trace_connectorDropFailed_leaks_hbm_blocks_nextRequest :
    let cfg : Caller.Cfg := ⟨Caller.connectorDropFailed, .fail⟩
    let failEvs : List Ev :=
      [.reqStep 0 (.send .startFail), .reqStep 0 (.send .publish)]
    ((sys cfg [0] [1]).run failEvs).map
      (fun st => st.reqs.map (fun r => (Caller.leakP r.caller, r.caller.pHeld, r.pipe.send.published))) =
    some [(true, true, some false)] ∧
    (sys cfg [0] [1]).run (failEvs ++ [.reqStep 0 .reclaim]) = none ∧
    (sys cfg [0] [1]).run (failEvs ++ [Ev.recycleSrc 0]) = none ∧
    (sys cfg [0] [1]).run (failEvs ++ [.nextRequest 0]) = none := by
  decide

/-- Mutant `connectorNaive`: failed receive reports `finished_recving` without
`loadError`, letting the scheduler promote transfer 0 to `.decoding` with
unwritten HBM (`[.junk]`). -/
theorem trace_connectorNaive_decodes_blank_hbm :
    let cfg : Caller.Cfg := ⟨Caller.connectorNaive, .recompute⟩
    ((sys cfg [0] [1]).run
      [.reqStep 0 (.recv .cancel), .reqStep 0 (.recv .publish), .callerPromote 0]).map
      (fun st => st.reqs.map (fun r =>
        (r.caller.dStatus, Caller.decodesUnwritten r.caller, r.pipe.dstHbm))) =
    some [(.decoding, true, [.junk])] := by
  decide

/-- Unarmed happy path (`sysUnarmed`): transfer 0 rejects D2H before `.armRecv`,
completes to `.decoding` with `[.kv 0]` and recycles, and spawned transfer 1
also starts unarmed and rejects D2H before `.armRecv`. -/
theorem trace_unarmed_twoChannel_happy_and_recycle :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    let evs : List Ev :=
      [.reqStep 0 .armRecv] ++
      (send1.map (.reqStep 0)) ++
      (recv1.map (.reqStep 0)) ++
      [.callerPromote 0, .callerFinish 0, .nextRequest 0]
    (sysUnarmed cfg [0] [1]).run [.reqStep 0 (.send (.d2hIssue 0 true))] = none ∧
    ((sysUnarmed cfg [0] [1]).run evs).map
      (fun st => st.reqs.map (fun r =>
        (r.pipe.armed, r.caller.pHeld, r.caller.dHeld, r.pipe.dstHbm))) =
    some [(true, false, false, [.kv 0]), (false, true, true, [.junk])] ∧
    (sysUnarmed cfg [0] [1]).run (evs ++ [.reqStep 1 (.send (.d2hIssue 0 true))]) = none := by
  decide

/-- Overlapped recycle: `Ev.recycleSrc 0` spawns transfer 1 after send publication
while transfer 0's receive is still pending and later promotes to `.decoding`
with `[.kv 0]`. -/
theorem trace_overlapped_recycleSrc :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    ((sys cfg [0] [1]).run
      ((send1.map (.reqStep 0)) ++
       [Ev.recycleSrc 0] ++
       (recv1.map (.reqStep 0)) ++
       [.callerPromote 0])).map
      (fun st => st.reqs.map (fun r =>
        (r.pipe.reclaimed, r.caller.pHeld, r.caller.dStatus, r.pipe.dstHbm))) =
    some [(true, false, .decoding, [.kv 0]), (false, true, .waitingRemoteKv, [.junk])] := by
  decide

/-- Shipping `connectorTwoChannel` under `.recompute`: failed receive promotes
to `.recomputing`, releases `dHeld` with `Caller.violates = false`, and enables
`.nextRequest 0`. -/
theorem trace_twoChannel_failed_recv_recomputes_and_recycles :
    let cfg : Caller.Cfg := ⟨Caller.connectorTwoChannel, .recompute⟩
    let evs : List Ev :=
      (send1.map (.reqStep 0)) ++
      [.reqStep 0 (.recv .cancel), .reqStep 0 (.recv .publish), .callerPromote 0]
    ((sys cfg [0] [1]).run evs).map
      (fun st => st.reqs.map (fun r =>
        (r.caller.dStatus, r.caller.dHeld, Caller.violates r.caller))) =
    some [(.recomputing, false, false)] ∧
    ((sys cfg [0] [1]).run (evs ++ [.nextRequest 0])).isSome = true := by
  decide

end TpuSyncVerify.Transfer.EndToEnd.Reshard

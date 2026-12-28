import TpuSyncVerify.Transfer.EndToEnd.CallerBridge
import TpuSyncVerify.Common.ListAux

/-!
# Generic synchronized-product composition across `poll_stats()`

Shared transition system and proofs connecting `Transfer.Caller` (above
`poll_stats()`) to any multi-request transfer pipeline (below `poll_stats()`)
satisfying `PipeLaws`. Both `EndToEnd/PrefillDecode.lean` and
`EndToEnd/Reshard.lean` instantiate this module without duplicating the
coupled invariant, quietness, or progress proofs.

`PipeOps` holds only computational data (no `Prop` fields) so executable
`by decide` traces evaluate directly.
-/

namespace TpuSyncVerify.Transfer.EndToEnd.Coupled

open TpuSyncVerify.Transfer

/-- Computational interface for a single-request transfer pipeline. -/
structure PipeOps (P E M : Type) [DecidableEq M] where
  init : P
  step : P → E → Option P
  isSendPublish : E → Bool
  isRecvPublish : E → Bool
  isReclaim : E → Bool
  isRecycleEv : E → Bool
  sendStatusOk : P → Bool
  recvStatusOk : P → Bool
  sendHasStaging : P → Bool
  recvHasStaging : P → Bool
  sendHbm : P → M
  recvHbm : P → M
  sendStaging : P → M
  recvStaging : P → M
  recycleSendBufs : P → P
  recycleAllBufs : P → P
  corruptBuffers : P → P

/-- Proof obligations connecting `PipeOps` to a pipeline invariant `Inv`. -/
structure PipeLaws {P E M : Type} [DecidableEq M] (ops : PipeOps P E M) (Inv : P → Prop) where
  sendPublished : P → Option Bool
  recvPublished : P → Option Bool
  inv_init : Inv ops.init
  sendPub_init : sendPublished ops.init = none
  recvPub_init : recvPublished ops.init = none
  step_inv : ∀ {r r' : P} {e : E}, Inv r → ops.step r e = some r' → Inv r'
  send_pub : ∀ {r r' : P} {e : E}, ops.isSendPublish e = true → ops.step r e = some r' →
    sendPublished r = none ∧ sendPublished r' = some (ops.sendStatusOk r) ∧
      recvPublished r' = recvPublished r
  recv_pub : ∀ {r r' : P} {e : E}, ops.isRecvPublish e = true → ops.step r e = some r' →
    recvPublished r = none ∧ recvPublished r' = some (ops.recvStatusOk r) ∧
      sendPublished r' = sendPublished r
  pubs_frame : ∀ {r r' : P} {e : E}, ops.isSendPublish e = false →
    ops.isRecvPublish e = false → ops.step r e = some r' →
    sendPublished r' = sendPublished r ∧ recvPublished r' = recvPublished r
  reclaim_requires_pub : ∀ {r r' : P} {e : E}, ops.isReclaim e = true →
    ops.step r e = some r' → sendPublished r ≠ none
  wroteReleased_false : ∀ {r r' : P} {e : E}, Inv r → ops.step r e = some r' →
    ops.isRecycleEv e = false →
    (sendPublished r ≠ none → ops.sendHbm r' = ops.sendHbm r) ∧
    (ops.sendHasStaging r = false → ops.sendStaging r' = ops.sendStaging r) ∧
    (ops.recvHasStaging r = false → ops.recvStaging r' = ops.recvStaging r) ∧
    (recvPublished r ≠ none → ops.recvHbm r' = ops.recvHbm r)
  recvHbm_quiet : ∀ {r r' : P} {e : E}, Inv r → recvPublished r ≠ none →
    ops.step r e = some r' →
    ops.recvHbm r' = ops.recvHbm r ∧ recvPublished r' ≠ none
  inv_recycleSend : ∀ {r : P}, Inv r → ops.sendHasStaging r = false →
    sendPublished r ≠ none →
    Inv (ops.recycleSendBufs r) ∧
      sendPublished (ops.recycleSendBufs r) = sendPublished r ∧
      recvPublished (ops.recycleSendBufs r) = recvPublished r ∧
      ops.recvHbm (ops.recycleSendBufs r) = ops.recvHbm r
  inv_recycleAll : ∀ {r : P}, Inv r → ops.sendHasStaging r = false →
    ops.recvHasStaging r = false → sendPublished r ≠ none → recvPublished r ≠ none →
    Inv (ops.recycleAllBufs r) ∧
      sendPublished (ops.recycleAllBufs r) = sendPublished r ∧
      recvPublished (ops.recycleAllBufs r) = recvPublished r ∧
      ops.recvHbm (ops.recycleAllBufs r) = ops.recvHbm r
  can_handoff : ∀ {r : P}, Inv r →
    ∃ evs r', System.runFrom ⟨ops.init, ops.step⟩ r evs = some r' ∧
      ops.sendHasStaging r' = false ∧ ops.recvHasStaging r' = false ∧
      sendPublished r' ≠ none ∧ recvPublished r' ≠ none

/-! ## Coupled transition system -/

/-- A single request/transfer pairing a pipeline with its `Caller.S` state. -/
structure Req (P : Type) where
  pipe : P
  caller : Caller.S
  deriving Repr, DecidableEq

/-- Coupled multi-request state. -/
structure State (P : Type) where
  reqs : List (Req P)
  deriving Repr, DecidableEq

inductive Ev (E : Type) where
  /-- Request `idx` takes a pipeline step `e`; send/receive publish synchronize
  with `Caller.pOutcome` / `Caller.dOutcome`, and reclaim requires `!caller.pHeld`. -/
  | reqStep (idx : Nat) (e : E)
  /-- Decode scheduler promotes request `idx`. -/
  | callerPromote (idx : Nat)
  /-- Decode scheduler finishes request `idx`. -/
  | callerFinish (idx : Nat)
  /-- Once the caller has released producer HBM and the send session has
  released staging, recycle producer buffers and spawn a fresh request. -/
  | recycleSend (idx : Nat)
  /-- Once the caller has released both HBM buffers and both sessions have
  released staging, recycle all released buffers and spawn a fresh request. -/
  | nextRequest (idx : Nat)
  deriving Repr, DecidableEq

section SystemDefs
variable {P E M : Type} [DecidableEq M] (ops : PipeOps P E M)

/-- Coupled write-after-release detector: checks caller-owned HBM against
`!cal.pHeld` / `!cal.dHeld` and session-owned staging against `!hasStaging`. -/
def coupledWroteReleased (r r' : P) (cal : Caller.S) : Bool :=
  (!cal.pHeld && ops.sendHbm r' != ops.sendHbm r) ||
  (!ops.sendHasStaging r && ops.sendStaging r' != ops.sendStaging r) ||
  (!ops.recvHasStaging r && ops.recvStaging r' != ops.recvStaging r) ||
  (!cal.dHeld && ops.recvHbm r' != ops.recvHbm r)

def reqStepFn (cfg : Caller.Cfg) (req : Req P) (e : E) : Option (Req P) :=
  if ops.isSendPublish e then
    match ops.step req.pipe e with
    | none => none
    | some r' =>
      (Caller.pOutcome cfg (ops.sendStatusOk req.pipe) req.caller).map fun c' => ⟨r', c'⟩
  else if ops.isRecvPublish e then
    match ops.step req.pipe e with
    | none => none
    | some r' =>
      (Caller.dOutcome cfg (ops.recvStatusOk req.pipe) req.caller).map fun c' => ⟨r', c'⟩
  else if ops.isReclaim e then
    if !req.caller.pHeld then
      (ops.step req.pipe e).map fun r' => ⟨r', req.caller⟩
    else none
  else
    (ops.step req.pipe e).map fun r' => ⟨r', req.caller⟩

def State.spawnAfterRecycle (st : State P) (idx : Nat) (req' : Req P) : State P :=
  { reqs := (st.reqs.set idx req') ++ [⟨ops.init, Caller.init⟩] }

def corruptReq (req : Req P) : Req P :=
  { req with pipe := ops.corruptBuffers req.pipe }

def step (cfg : Caller.Cfg) (st : State P) : Ev E → Option (State P)
  | .reqStep idx e =>
    match st.reqs[idx]? with
    | none => none
    | some req =>
      (reqStepFn ops cfg req e).map fun req' =>
        let reqs' := st.reqs.set idx req'
        if !ops.isRecycleEv e && coupledWroteReleased ops req.pipe req'.pipe req.caller then
          { reqs := reqs'.map (corruptReq ops) }
        else
          { reqs := reqs' }
  | .callerPromote idx =>
    match st.reqs[idx]? with
    | none => none
    | some req =>
      (Caller.promote req.caller).map fun c' =>
        { reqs := st.reqs.set idx ⟨req.pipe, c'⟩ }
  | .callerFinish idx =>
    match st.reqs[idx]? with
    | none => none
    | some req =>
      (Caller.finish req.caller).map fun c' =>
        { reqs := st.reqs.set idx ⟨req.pipe, c'⟩ }
  | .recycleSend idx =>
    match st.reqs[idx]? with
    | none => none
    | some req =>
      if !req.caller.pHeld && !ops.sendHasStaging req.pipe then
        some (State.spawnAfterRecycle ops st idx ⟨ops.recycleSendBufs req.pipe, req.caller⟩)
      else none
  | .nextRequest idx =>
    match st.reqs[idx]? with
    | none => none
    | some req =>
      if !req.caller.pHeld && !req.caller.dHeld &&
         !ops.sendHasStaging req.pipe && !ops.recvHasStaging req.pipe then
        some (State.spawnAfterRecycle ops st idx ⟨ops.recycleAllBufs req.pipe, req.caller⟩)
      else none

def init : State P := { reqs := [⟨ops.init, Caller.init⟩] }

def sys (cfg : Caller.Cfg) : System (State P) (Ev E) := ⟨init ops, step ops cfg⟩

end SystemDefs

/-! ## Inductive invariant and generic theorems -/

section Proofs
variable {P E M : Type} [DecidableEq M] {ops : PipeOps P E M} {Inv : P → Prop}
variable (laws : PipeLaws ops Inv)

structure ReqInv (req : Req P) : Prop where
  pipeInv : Inv req.pipe
  callerInv : Caller.Inv req.caller
  noEarlyFree : CallerNoEarlyFree req.caller
  sendPub_eq : req.caller.sendPub = laws.sendPublished req.pipe
  recvPub_eq : req.caller.recvPub = laws.recvPublished req.pipe

def CoupledInv (st : State P) : Prop :=
  ∀ req ∈ st.reqs, ReqInv laws req

private theorem pub_ne_none_of_held_false {pub : Option Bool} {calPub : Option Bool}
    {held : Bool} (heq : calPub = pub) (hne : calPub = none → held = true)
    (hf : held = false) : pub ≠ none := by
  intro hn
  rw [← heq] at hn
  have := hne hn
  rw [hf] at this
  cases this

theorem not_coupledWroteReleased {req req' : Req P} {e : E}
    (h : ReqInv laws req) (hs : ops.step req.pipe e = some req'.pipe) :
    (!ops.isRecycleEv e && coupledWroteReleased ops req.pipe req'.pipe req.caller) = false := by
  cases hrec : ops.isRecycleEv e
  · obtain ⟨qS, qSS, qRS, qR⟩ := laws.wroteReleased_false h.pipeInv hs hrec
    simp only [Bool.not_false, Bool.true_and, coupledWroteReleased,
      Bool.or_eq_false_iff, Bool.and_eq_false_iff, Bool.not_eq_false', bne_eq_false_iff_eq]
    refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
    · cases hp : req.caller.pHeld
      · right; exact qS (pub_ne_none_of_held_false h.sendPub_eq h.noEarlyFree.1 hp)
      · left; rfl
    · cases hss : ops.sendHasStaging req.pipe
      · right; exact qSS hss
      · left; rfl
    · cases hrs : ops.recvHasStaging req.pipe
      · right; exact qRS hrs
      · left; rfl
    · cases hd : req.caller.dHeld
      · right; exact qR (pub_ne_none_of_held_false h.recvPub_eq h.noEarlyFree.2 hd)
      · left; rfl
  · simp

theorem reqStepFn_pipe {cfg : Caller.Cfg} {req req' : Req P} {e : E}
    (hs : reqStepFn ops cfg req e = some req') :
    ops.step req.pipe e = some req'.pipe := by
  unfold reqStepFn at hs
  split at hs
  · cases hp : ops.step req.pipe e with
    | none => simp [hp] at hs
    | some r' => simp only [hp, Option.map_eq_some_iff] at hs; obtain ⟨_, _, rfl⟩ := hs; rfl
  · split at hs
    · cases hp : ops.step req.pipe e with
      | none => simp [hp] at hs
      | some r' => simp only [hp, Option.map_eq_some_iff] at hs; obtain ⟨_, _, rfl⟩ := hs; rfl
    · split at hs
      · split at hs
        · simp only [Option.map_eq_some_iff] at hs; obtain ⟨_, hr', rfl⟩ := hs; exact hr'
        · cases hs
      · simp only [Option.map_eq_some_iff] at hs; obtain ⟨_, hr', rfl⟩ := hs; exact hr'

theorem reqStepFn_inv {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {req req' : Req P} {e : E}
    (h : ReqInv laws req) (hs : reqStepFn ops cfg req e = some req') : ReqInv laws req' := by
  unfold reqStepFn at hs
  by_cases hsp : ops.isSendPublish e = true
  · simp only [hsp, ↓reduceIte] at hs
    cases hp : ops.step req.pipe e with
    | none => simp [hp] at hs
    | some r' =>
      simp only [hp, Option.map_eq_some_iff] at hs
      obtain ⟨c', hco, rfl⟩ := hs
      obtain ⟨_, hrS, hrR⟩ := laws.send_pub hsp hp
      obtain ⟨_, hcS, hcR⟩ := pOutcome_pubs hco
      exact ⟨laws.step_inv h.pipeInv hp, Caller.inv_pOutcome hc h.callerInv hco,
        callerNoEarlyFree_pOutcome h.noEarlyFree hco,
        hcS.trans hrS.symm, hcR.trans (h.recvPub_eq.trans hrR.symm)⟩
  · have hspF : ops.isSendPublish e = false := Bool.eq_false_iff.mpr hsp
    simp only [hspF, Bool.false_eq_true, ↓reduceIte] at hs
    by_cases hrp : ops.isRecvPublish e = true
    · simp only [hrp, ↓reduceIte] at hs
      cases hp : ops.step req.pipe e with
      | none => simp [hp] at hs
      | some r' =>
        simp only [hp, Option.map_eq_some_iff] at hs
        obtain ⟨c', hco, rfl⟩ := hs
        obtain ⟨_, hrR, hrS⟩ := laws.recv_pub hrp hp
        obtain ⟨_, hcR, hcS⟩ := dOutcome_pubs hco
        exact ⟨laws.step_inv h.pipeInv hp, Caller.inv_dOutcome hc h.callerInv hco,
          callerNoEarlyFree_dOutcome h.noEarlyFree hco,
          hcS.trans (h.sendPub_eq.trans hrS.symm), hcR.trans hrR.symm⟩
    · have hrpF : ops.isRecvPublish e = false := Bool.eq_false_iff.mpr hrp
      simp only [hrpF, Bool.false_eq_true, ↓reduceIte] at hs
      have hpipe : ∃ r', ops.step req.pipe e = some r' ∧ req' = ⟨r', req.caller⟩ := by
        split at hs
        · split at hs
          · simp only [Option.map_eq_some_iff] at hs
            obtain ⟨r', hr', rfl⟩ := hs; exact ⟨r', hr', rfl⟩
          · cases hs
        · simp only [Option.map_eq_some_iff] at hs
          obtain ⟨r', hr', rfl⟩ := hs; exact ⟨r', hr', rfl⟩
      obtain ⟨r', hr', rfl⟩ := hpipe
      obtain ⟨hrS, hrR⟩ := laws.pubs_frame hspF hrpF hr'
      exact ⟨laws.step_inv h.pipeInv hr', h.callerInv, h.noEarlyFree,
        h.sendPub_eq.trans hrS.symm, h.recvPub_eq.trans hrR.symm⟩

private theorem reqInv_init : ReqInv laws ⟨ops.init, Caller.init⟩ :=
  ⟨laws.inv_init, Caller.inv_init, callerNoEarlyFree_init,
    laws.sendPub_init.symm, laws.recvPub_init.symm⟩

theorem coupledInv_init : CoupledInv laws (init ops) := by
  intro req hr
  simp only [init, List.mem_singleton] at hr
  subst hr
  exact reqInv_init laws

private theorem spawnAfterRecycle_inv {idx : Nat} {st : State P} {req' : Req P}
    (h : CoupledInv laws st) (hr' : ReqInv laws req') :
    CoupledInv laws (State.spawnAfterRecycle ops st idx req') := by
  intro x hx
  simp only [State.spawnAfterRecycle, List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · rcases mem_set_cases hx with rfl | hx
    · exact hr'
    · exact h x hx
  · exact reqInv_init laws

theorem coupledStep_inv {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {st st' : State P} {ev : Ev E}
    (h : CoupledInv laws st) (hs : step ops cfg st ev = some st') :
    CoupledInv laws st' := by
  cases ev with
  | reqStep idx e =>
    simp only [step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp [hget] at hs
    | some req =>
      simp only [hget, Option.map_eq_some_iff] at hs
      obtain ⟨req', hreq', rfl⟩ := hs
      have hrinv := h req (getElem?_mem hget)
      have hwf := not_coupledWroteReleased laws hrinv (reqStepFn_pipe hreq')
      simp only [hwf, Bool.false_eq_true, ↓reduceIte]
      intro x hx
      rcases mem_set_cases hx with rfl | hx
      · exact reqStepFn_inv laws hc hrinv hreq'
      · exact h x hx
  | callerPromote idx =>
    simp only [step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp [hget] at hs
    | some req =>
      simp only [hget, Option.map_eq_some_iff] at hs
      obtain ⟨c', hp, rfl⟩ := hs
      have hrinv := h req (getElem?_mem hget)
      obtain ⟨hcS, hcR⟩ := promote_pubs hp
      intro x hx
      rcases mem_set_cases hx with rfl | hx
      · exact ⟨hrinv.pipeInv, Caller.inv_promote hrinv.callerInv hp,
          callerNoEarlyFree_promote hrinv.callerInv hrinv.noEarlyFree hp,
          hcS.trans hrinv.sendPub_eq, hcR.trans hrinv.recvPub_eq⟩
      · exact h x hx
  | callerFinish idx =>
    simp only [step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp [hget] at hs
    | some req =>
      simp only [hget, Option.map_eq_some_iff] at hs
      obtain ⟨c', hf, rfl⟩ := hs
      have hrinv := h req (getElem?_mem hget)
      obtain ⟨hcS, hcR⟩ := finish_pubs hf
      intro x hx
      rcases mem_set_cases hx with rfl | hx
      · exact ⟨hrinv.pipeInv, Caller.inv_finish hrinv.callerInv hf,
          callerNoEarlyFree_finish hrinv.callerInv hrinv.noEarlyFree hf,
          hcS.trans hrinv.sendPub_eq, hcR.trans hrinv.recvPub_eq⟩
      · exact h x hx
  | recycleSend idx =>
    simp only [step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp [hget] at hs
    | some req =>
      simp only [hget] at hs
      split at hs
      · rename_i hg
        cases hs
        have hrinv := h req (getElem?_mem hget)
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hg
        have hpubS := pub_ne_none_of_held_false hrinv.sendPub_eq hrinv.noEarlyFree.1 hg.1
        obtain ⟨hi', hs', hr', _⟩ := laws.inv_recycleSend hrinv.pipeInv hg.2 hpubS
        exact spawnAfterRecycle_inv laws h
          ⟨hi', hrinv.callerInv, hrinv.noEarlyFree,
            hrinv.sendPub_eq.trans hs'.symm, hrinv.recvPub_eq.trans hr'.symm⟩
      · cases hs
  | nextRequest idx =>
    simp only [step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp [hget] at hs
    | some req =>
      simp only [hget] at hs
      split at hs
      · rename_i hg
        cases hs
        have hrinv := h req (getElem?_mem hget)
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hg
        have hpubS := pub_ne_none_of_held_false hrinv.sendPub_eq hrinv.noEarlyFree.1 hg.1.1.1
        have hpubR := pub_ne_none_of_held_false hrinv.recvPub_eq hrinv.noEarlyFree.2 hg.1.1.2
        obtain ⟨hi', hs', hr', _⟩ := laws.inv_recycleAll hrinv.pipeInv hg.1.2 hg.2 hpubS hpubR
        exact spawnAfterRecycle_inv laws h
          ⟨hi', hrinv.callerInv, hrinv.noEarlyFree,
            hrinv.sendPub_eq.trans hs'.symm, hrinv.recvPub_eq.trans hr'.symm⟩
      · cases hs

theorem reachable_coupledInv {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {st : State P} (h : (sys ops cfg).Reachable st) : CoupledInv laws st :=
  (sys ops cfg).reachable_induction (coupledInv_init laws)
    (fun _ _ _ hi hs => coupledStep_inv laws hc hi hs) h

/-- **KV data integrity (base):** under `Caller.Contract`, reaching `.decoding`
implies `Inv req.pipe` and `recvPublished req.pipe = some true`. -/
theorem decoding_recvPub {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {st : State P} {idx : Nat} {req : Req P}
    (h : (sys ops cfg).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding) :
    Inv req.pipe ∧ laws.recvPublished req.pipe = some true := by
  have hrinv := (reachable_coupledInv laws hc h) req (getElem?_mem hreq)
  exact ⟨hrinv.pipeInv, hrinv.recvPub_eq.symm.trans (hrinv.callerInv.d_dec hdec)⟩

private theorem spawnAfterRecycle_recvHbm_quiet {st : State P} {idx j : Nat}
    {req reqj' : Req P} (hreq : st.reqs[idx]? = some req)
    (hp : laws.recvPublished req.pipe ≠ none)
    (hd : j = idx → ops.recvHbm reqj'.pipe = ops.recvHbm req.pipe ∧
      laws.recvPublished reqj'.pipe = laws.recvPublished req.pipe) :
    ∃ req', (State.spawnAfterRecycle ops st j reqj').reqs[idx]? = some req' ∧
      ops.recvHbm req'.pipe = ops.recvHbm req.pipe ∧ laws.recvPublished req'.pipe ≠ none := by
  have hlt : idx < st.reqs.length := lt_length_of_getElem?_eq hreq
  have hlen_set : idx < (st.reqs.set j reqj').length := by rw [List.length_set]; exact hlt
  by_cases hji : j = idx
  · subst hji
    obtain ⟨hd', hp'⟩ := hd rfl
    refine ⟨reqj', ?_, hd', hp' ▸ hp⟩
    simp [State.spawnAfterRecycle, List.getElem?_append_left hlen_set, List.getElem?_set_self hlt]
  · refine ⟨req, ?_, rfl, hp⟩
    simp [State.spawnAfterRecycle, List.getElem?_append_left hlen_set, List.getElem?_set_ne hji, hreq]

private theorem coupledStep_recvHbm_quiet {cfg : Caller.Cfg}
    {st st' : State P} {idx : Nat} {req : Req P} {ev : Ev E}
    (hinv : CoupledInv laws st) (hreq : st.reqs[idx]? = some req)
    (hp : laws.recvPublished req.pipe ≠ none) (hs : step ops cfg st ev = some st') :
    ∃ req', st'.reqs[idx]? = some req' ∧
      ops.recvHbm req'.pipe = ops.recvHbm req.pipe ∧ laws.recvPublished req'.pipe ≠ none := by
  have hlt : idx < st.reqs.length := lt_length_of_getElem?_eq hreq
  cases ev with
  | reqStep j e =>
    simp only [step] at hs
    cases hget : st.reqs[j]? with
    | none => simp [hget] at hs
    | some reqj =>
      simp only [hget, Option.map_eq_some_iff] at hs
      obtain ⟨reqj', hreqj', rfl⟩ := hs
      have hrinv := hinv reqj (getElem?_mem hget)
      have hpipe := reqStepFn_pipe hreqj'
      have hwf := not_coupledWroteReleased laws hrinv hpipe
      simp only [hwf, Bool.false_eq_true, ↓reduceIte]
      by_cases hji : j = idx
      · subst hji; rw [hreq, Option.some.injEq] at hget; subst hget
        obtain ⟨hq, hp'⟩ := laws.recvHbm_quiet hrinv.pipeInv hp hpipe
        exact ⟨reqj', List.getElem?_set_self hlt, hq, hp'⟩
      · exact ⟨req, by rw [List.getElem?_set_ne hji, hreq], rfl, hp⟩
  | callerPromote j =>
    simp only [step] at hs
    cases hget : st.reqs[j]? with
    | none => simp [hget] at hs
    | some reqj =>
      simp only [hget, Option.map_eq_some_iff] at hs
      obtain ⟨c', _, rfl⟩ := hs
      by_cases hji : j = idx
      · subst hji; rw [hreq, Option.some.injEq] at hget; subst hget
        exact ⟨⟨req.pipe, c'⟩, List.getElem?_set_self hlt, rfl, hp⟩
      · exact ⟨req, by rw [List.getElem?_set_ne hji, hreq], rfl, hp⟩
  | callerFinish j =>
    simp only [step] at hs
    cases hget : st.reqs[j]? with
    | none => simp [hget] at hs
    | some reqj =>
      simp only [hget, Option.map_eq_some_iff] at hs
      obtain ⟨c', _, rfl⟩ := hs
      by_cases hji : j = idx
      · subst hji; rw [hreq, Option.some.injEq] at hget; subst hget
        exact ⟨⟨req.pipe, c'⟩, List.getElem?_set_self hlt, rfl, hp⟩
      · exact ⟨req, by rw [List.getElem?_set_ne hji, hreq], rfl, hp⟩
  | recycleSend j =>
    simp only [step] at hs
    cases hget : st.reqs[j]? with
    | none => simp [hget] at hs
    | some reqj =>
      simp only [hget] at hs
      split at hs
      · rename_i hg
        cases hs
        have hrinv := hinv reqj (getElem?_mem hget)
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hg
        have hpubS := pub_ne_none_of_held_false hrinv.sendPub_eq hrinv.noEarlyFree.1 hg.1
        obtain ⟨_, _, hr', hm'⟩ := laws.inv_recycleSend hrinv.pipeInv hg.2 hpubS
        exact spawnAfterRecycle_recvHbm_quiet laws hreq hp fun hji => by
          subst hji; rw [hreq, Option.some.injEq] at hget; subst hget; exact ⟨hm', hr'⟩
      · cases hs
  | nextRequest j =>
    simp only [step] at hs
    cases hget : st.reqs[j]? with
    | none => simp [hget] at hs
    | some reqj =>
      simp only [hget] at hs
      split at hs
      · rename_i hg
        cases hs
        have hrinv := hinv reqj (getElem?_mem hget)
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hg
        have hpubS := pub_ne_none_of_held_false hrinv.sendPub_eq hrinv.noEarlyFree.1 hg.1.1.1
        have hpubR := pub_ne_none_of_held_false hrinv.recvPub_eq hrinv.noEarlyFree.2 hg.1.1.2
        obtain ⟨_, _, hr', hm'⟩ := laws.inv_recycleAll hrinv.pipeInv hg.1.2 hg.2 hpubS hpubR
        exact spawnAfterRecycle_recvHbm_quiet laws hreq hp fun hji => by
          subst hji; rw [hreq, Option.some.injEq] at hget; subst hget; exact ⟨hm', hr'⟩
      · cases hs

private theorem coupledRunFrom_recvHbm_quiet {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {idx : Nat} :
    ∀ (evs : List (Ev E)) {st st' : State P} {req : Req P},
      CoupledInv laws st → st.reqs[idx]? = some req → laws.recvPublished req.pipe ≠ none →
      (sys ops cfg).runFrom st evs = some st' →
      ∃ req', st'.reqs[idx]? = some req' ∧ ops.recvHbm req'.pipe = ops.recvHbm req.pipe
  | [], _, _, req, _, hreq, _, hr => by
    simp [System.runFrom] at hr; subst hr
    exact ⟨req, hreq, rfl⟩
  | ev :: evs, st, st', req, hinv, hreq, hp, hr => by
    simp only [System.runFrom, sys, List.foldlM_cons] at hr
    cases hse : step ops cfg st ev with
    | none => simp [hse] at hr
    | some st₁ =>
      simp only [hse] at hr
      obtain ⟨req₁, hreq₁, hd₁, hp₁⟩ := coupledStep_recvHbm_quiet laws hinv hreq hp hse
      obtain ⟨req', hreq', hd'⟩ :=
        coupledRunFrom_recvHbm_quiet hc evs
          (coupledStep_inv laws hc hinv hse) hreq₁ hp₁ hr
      exact ⟨req', hreq', hd'.trans hd₁⟩

/-- **KV data integrity (persistence):** once request `idx` enters `.decoding`,
its destination HBM stays unchanged across every subsequent coupled trace. -/
theorem decoding_recvHbm_quiet (laws : PipeLaws ops Inv)
    {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {st st' : State P} {idx : Nat} {req : Req P}
    (h : (sys ops cfg).Reachable st)
    (hreq : st.reqs[idx]? = some req)
    (hdec : req.caller.dStatus = .decoding)
    (evs : List (Ev E))
    (hr : (sys ops cfg).runFrom st evs = some st') :
    ∃ req', st'.reqs[idx]? = some req' ∧ ops.recvHbm req'.pipe = ops.recvHbm req.pipe := by
  have hinv := reachable_coupledInv laws hc h
  have hrinv := hinv req (getElem?_mem hreq)
  have hpub : laws.recvPublished req.pipe = some true :=
    hrinv.recvPub_eq.symm.trans (hrinv.callerInv.d_dec hdec)
  exact coupledRunFrom_recvHbm_quiet laws hc evs hinv hreq (by simp [hpub]) hr

/-- **HBM safety (base):** releasing producer/consumer HBM implies the
corresponding pipeline publication occurred, `Caller.Safe` holds, and no
transfer step triggers `coupledWroteReleased`. -/
theorem hbm_safe {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {st : State P} {idx : Nat} {req : Req P}
    (h : (sys ops cfg).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    Inv req.pipe ∧
    (req.caller.pHeld = false → laws.sendPublished req.pipe ≠ none) ∧
    (req.caller.dHeld = false → laws.recvPublished req.pipe ≠ none) ∧
    Caller.Safe req.caller ∧
    (∀ e req', reqStepFn ops cfg req e = some req' →
      (!ops.isRecycleEv e && coupledWroteReleased ops req.pipe req'.pipe req.caller) = false) := by
  have hrinv := (reachable_coupledInv laws hc h) req (getElem?_mem hreq)
  exact ⟨hrinv.pipeInv,
    fun hpH => pub_ne_none_of_held_false hrinv.sendPub_eq hrinv.noEarlyFree.1 hpH,
    fun hdH => pub_ne_none_of_held_false hrinv.recvPub_eq hrinv.noEarlyFree.2 hdH,
    Caller.inv_safe hrinv.callerInv,
    fun _ _ hst => not_coupledWroteReleased laws hrinv (reqStepFn_pipe hst)⟩

private theorem liftPipeStep_some {cfg : Caller.Cfg}
    {req : Req P} {e : E} {r' : P}
    (h : ReqInv laws req) (hs : ops.step req.pipe e = some r') :
    ∃ req', reqStepFn ops cfg req e = some req' ∧ req'.pipe = r' := by
  unfold reqStepFn
  by_cases hsp : ops.isSendPublish e = true
  · simp only [hsp, ↓reduceIte, hs]
    obtain ⟨hnone, _, _⟩ := laws.send_pub hsp hs
    have hcn : req.caller.sendPub = none := h.sendPub_eq.trans hnone
    let c' := Caller.applySend (cfg.conn.onSend (ops.sendStatusOk req.pipe))
      { req.caller with sendPub := some (ops.sendStatusOk req.pipe) }
    exact ⟨⟨r', c'⟩, by simp [Caller.pOutcome, hcn, c'], rfl⟩
  · have hspF : ops.isSendPublish e = false := Bool.eq_false_iff.mpr hsp
    simp only [hspF, Bool.false_eq_true, ↓reduceIte]
    by_cases hrp : ops.isRecvPublish e = true
    · simp only [hrp, ↓reduceIte, hs]
      obtain ⟨hnone, _, _⟩ := laws.recv_pub hrp hs
      have hcn : req.caller.recvPub = none := h.recvPub_eq.trans hnone
      let c' := Caller.applyRecv cfg.policy (cfg.conn.onRecv (ops.recvStatusOk req.pipe))
        { req.caller with recvPub := some (ops.recvStatusOk req.pipe) }
      exact ⟨⟨r', c'⟩, by simp [Caller.dOutcome, hcn, c'], rfl⟩
    · have hrpF : ops.isRecvPublish e = false := Bool.eq_false_iff.mpr hrp
      simp only [hrpF, Bool.false_eq_true, ↓reduceIte]
      by_cases hrc : ops.isReclaim e = true
      · have hpub : req.caller.sendPub ≠ none :=
          h.sendPub_eq.symm ▸ (laws.reclaim_requires_pub hrc hs)
        have hpF := pHeld_false_of_sendPub_ne_none h.callerInv hpub
        exact ⟨⟨r', req.caller⟩, by simp [hrc, hpF, hs], rfl⟩
      · exact ⟨⟨r', req.caller⟩, by simp [Bool.eq_false_iff.mpr hrc, hs], rfl⟩

private theorem runFrom_liftPipeEvs {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {idx : Nat} :
    ∀ (evs : List E) {st : State P} {req : Req P} {r' : P},
      CoupledInv laws st → st.reqs[idx]? = some req →
      System.runFrom ⟨ops.init, ops.step⟩ req.pipe evs = some r' →
      ∃ st' req', (sys ops cfg).runFrom st (evs.map (.reqStep idx)) = some st' ∧
        st'.reqs[idx]? = some req' ∧ req'.pipe = r' ∧ CoupledInv laws st'
  | [], st, req, r', hinv, hreq, hr => by
    simp [System.runFrom] at hr; subst hr
    exact ⟨st, req, rfl, hreq, rfl, hinv⟩
  | e :: evs, st, req, r', hinv, hreq, hr => by
    simp only [System.runFrom, sys, List.map_cons, List.foldlM_cons] at hr ⊢
    cases hse : ops.step req.pipe e with
    | none => simp [hse] at hr
    | some r₁ =>
      simp only [hse] at hr
      have hrinv := hinv req (getElem?_mem hreq)
      obtain ⟨req₁, hreqStep, hpipe₁⟩ := liftPipeStep_some laws (cfg := cfg) hrinv hse
      have hwf := not_coupledWroteReleased laws hrinv (reqStepFn_pipe hreqStep)
      have hstStep : step ops cfg st (.reqStep idx e) = some { reqs := st.reqs.set idx req₁ } := by
        simp only [step, hreq, hreqStep, Option.map_some, hwf, Bool.false_eq_true, ↓reduceIte]
      simp only [hstStep]
      have hinv₁ := coupledStep_inv laws hc hinv hstStep
      have hreq₁ : ({ reqs := st.reqs.set idx req₁ } : State P).reqs[idx]? = some req₁ :=
        List.getElem?_set_self (lt_length_of_getElem?_eq hreq)
      have hr₁ : System.runFrom ⟨ops.init, ops.step⟩ req₁.pipe evs = some r' := by
        simp only [System.runFrom, hpipe₁]; exact hr
      obtain ⟨st', req', hrun', hreq', hpipe', hinv'⟩ :=
        runFrom_liftPipeEvs hc evs hinv₁ hreq₁ hr₁
      refine ⟨st', req', ?_, hreq', hpipe', hinv'⟩
      dsimp only [bind, Option.bind]
      simpa only [System.runFrom, sys] using hrun'

private def liftLocalEv (idx : Nat) : LocalEv → Ev E
  | .promote => .callerPromote idx
  | .finish => .callerFinish idx

private theorem runFrom_liftLocalEvs {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {idx : Nat} :
    ∀ (evs : List LocalEv) {st : State P} {req : Req P} {c' : Caller.S},
      CoupledInv laws st → st.reqs[idx]? = some req →
      runLocal req.caller evs = some c' →
      ∃ st', (sys ops cfg).runFrom st (evs.map (liftLocalEv idx)) = some st' ∧
        st'.reqs[idx]? = some ⟨req.pipe, c'⟩ ∧ CoupledInv laws st'
  | [], st, req, c', hinv, hreq, hr => by
    simp [runLocal] at hr; subst hr
    exact ⟨st, rfl, hreq, hinv⟩
  | le :: evs, st, req, c', hinv, hreq, hr => by
    simp only [runLocal, sys, System.runFrom, List.map_cons, List.foldlM_cons] at hr ⊢
    cases hle : applyLocalEv req.caller le with
    | none => simp [hle] at hr
    | some c₁ =>
      simp only [hle] at hr
      have hstStep : step ops cfg st (liftLocalEv idx le) =
          some { reqs := st.reqs.set idx ⟨req.pipe, c₁⟩ } := by
        cases le <;> simp [liftLocalEv, applyLocalEv, step, hreq] at hle ⊢ <;> simp [hle]
      simp only [hstStep]
      have hinv₁ := coupledStep_inv laws hc hinv hstStep
      have hreq₁ : ({ reqs := st.reqs.set idx ⟨req.pipe, c₁⟩ } : State P).reqs[idx]? =
          some ⟨req.pipe, c₁⟩ :=
        List.getElem?_set_self (lt_length_of_getElem?_eq hreq)
      obtain ⟨st', hrun', hreq', hinv'⟩ :=
        runFrom_liftLocalEvs hc evs hinv₁ hreq₁ hr
      refine ⟨st', ?_, hreq', hinv'⟩
      dsimp only [bind, Option.bind]
      simpa only [System.runFrom, sys] using hrun'

/-- **Leak-free progress:** non-circular two-stage drain (pipeline to handoff,
then ≤2 caller-local events) releasing staging and HBM with no leaks and
enabling both `recycleSend idx` and `nextRequest idx`. -/
theorem progress (laws : PipeLaws ops Inv)
    {cfg : Caller.Cfg} (hc : Caller.Contract cfg.conn)
    {st : State P} {idx : Nat} {req : Req P}
    (h : (sys ops cfg).Reachable st)
    (hreq : st.reqs[idx]? = some req) :
    ∃ evs st' req',
      (sys ops cfg).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some req' ∧
      ops.sendHasStaging req'.pipe = false ∧
      ops.recvHasStaging req'.pipe = false ∧
      req'.caller.pHeld = false ∧
      req'.caller.dHeld = false ∧
      Caller.leakP req'.caller = false ∧
      Caller.leakD req'.caller = false ∧
      (step ops cfg st' (.recycleSend idx)).isSome = true ∧
      (step ops cfg st' (.nextRequest idx)).isSome = true := by
  have hinv := reachable_coupledInv laws hc h
  have hrinv := hinv req (getElem?_mem hreq)
  obtain ⟨evs₁, r₁, hr₁, hstS, hstR, hpubS, hpubR⟩ := laws.can_handoff hrinv.pipeInv
  obtain ⟨st₁, req₁, hrun₁, hreq₁, hpipe₁, hinv₁⟩ :=
    runFrom_liftPipeEvs laws hc evs₁ hinv hreq hr₁
  have hrinv₁ := hinv₁ req₁ (getElem?_mem hreq₁)
  have hcPubS : req₁.caller.sendPub ≠ none := hrinv₁.sendPub_eq.symm ▸ (hpipe₁.symm ▸ hpubS)
  have hcPubR : req₁.caller.recvPub ≠ none := hrinv₁.recvPub_eq.symm ▸ (hpipe₁.symm ▸ hpubR)
  have hpF := pHeld_false_of_sendPub_ne_none hrinv₁.callerInv hcPubS
  obtain ⟨levs, c₂, _, hrunL, hdF, hpEq, _, _, hcInv₂, _⟩ :=
    caller_can_release_dHeld hrinv₁.callerInv hrinv₁.noEarlyFree hcPubR
  obtain ⟨st₂, hrun₂, hreq₂, _⟩ := runFrom_liftLocalEvs laws hc levs hinv₁ hreq₁ hrunL
  have hstS' : ops.sendHasStaging req₁.pipe = false := hpipe₁.symm ▸ hstS
  have hstR' : ops.recvHasStaging req₁.pipe = false := hpipe₁.symm ▸ hstR
  have hpF₂ : c₂.pHeld = false := hpEq.trans hpF
  have hsafe := Caller.inv_safe hcInv₂
  simp only [Caller.Safe, Caller.violates, Bool.or_eq_false_iff] at hsafe
  refine ⟨evs₁.map (.reqStep idx) ++ levs.map (liftLocalEv idx), st₂, ⟨req₁.pipe, c₂⟩,
    (sys ops cfg).runFrom_append _ _ hrun₁ hrun₂, hreq₂,
    hstS', hstR', hpF₂, hdF, hsafe.1.1, hsafe.1.2, ?_, ?_⟩
  · simp [step, hreq₂, hpF₂, hstS']
  · simp [step, hreq₂, hpF₂, hdF, hstS', hstR']

end Proofs

end TpuSyncVerify.Transfer.EndToEnd.Coupled

import TpuSyncVerify.Common.ListAux
import TpuSyncVerify.Transfer.Reshard.MultiRequest
import TpuSyncVerify.Transfer.Reshard.SubPlanChain

/-! # `ControlPipeline.CoordPipe`: coordinator chain composed with `K` pipelines

Part of `TpuSyncVerify.Transfer.Reshard.ControlPipeline`; the module docstring
and source map live in `ControlPipeline.lean`. -/

namespace TpuSyncVerify.Transfer.Reshard.ControlPipeline

open TpuSyncVerify
open TpuSyncVerify.Transfer.Reshard
open TpuSyncVerify.Transfer.Reshard.SubPlanChain
open TpuSyncVerify.Transfer.Reshard.Coordinator (CoordPhase)

/-! ## Shared pipeline helpers -/

private theorem sendStep_fields {p p' : Pipeline} {e : Send.Ev}
    (hs : Pipeline.sendStep p e = some p') :
    p'.armed = p.armed ∧ p'.recv = p.recv := by
  cases e with
  | d2hIssue _ _ =>
    dsimp only [Pipeline.sendStep] at hs
    split at hs
    · obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, rfl⟩
    · cases hs
  | d2hDone _ _ | pushDone _ _ =>
    dsimp only [Pipeline.sendStep] at hs
    obtain ⟨_, _, hs'⟩ := Option.map_eq_some_iff.mp hs
    split at hs' <;> (subst hs'; exact ⟨rfl, rfl⟩)
  | startFail | execFinish | cancel | publish =>
    dsimp only [Pipeline.sendStep] at hs
    obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, rfl⟩

private theorem recvStep_fields {p p' : Pipeline} {e : Recv.Ev}
    (hs : Pipeline.recvStep p e = some p') :
    p'.armed = p.armed ∧ Recv.step .finishOnError p.recv e = some p'.recv := by
  cases e with
  | pushBegin | onPoolReceived _ =>
    dsimp only [Pipeline.recvStep] at hs
    split at hs
    · obtain ⟨rcv, hr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hr⟩
    · cases hs
  | h2dDone idx _ =>
    dsimp only [Pipeline.recvStep] at hs
    cases hp : p.recv.pools[idx]? with
    | none => rw [hp] at hs; cases hs
    | some pool =>
      rw [hp] at hs
      obtain ⟨rcv, hr, hs'⟩ := Option.map_eq_some_iff.mp hs
      split at hs' <;> (subst hs'; exact ⟨rfl, hr⟩)
  | pushEnd _ | h2dIssue _ _ | h2dReady _ | cancel | publish =>
    dsimp only [Pipeline.recvStep] at hs
    obtain ⟨rcv, hr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hr⟩

private theorem landStream_fields {p p' : Pipeline} {p_idx : Nat}
    (hs : Pipeline.landStream p p_idx = some p') :
    p'.armed = p.armed ∧ p'.recv = p.recv := by
  unfold Pipeline.landStream at hs
  split at hs
  · cases h1 : p.landedStreams[p_idx]? with
    | none => simp [h1] at hs
    | some k =>
      cases h2 : p.sentStreams[p_idx]? with
      | none => simp [h1, h2] at hs
      | some m =>
        cases h3 : p.wire[p_idx]? with
        | none => simp [h1, h2, h3] at hs
        | some c =>
          simp only [h1, h2, h3] at hs
          split at hs
          · injection hs with h; subst h; exact ⟨rfl, rfl⟩
          · cases hs
  · cases hs

theorem pipeline_step_armed_eq {p p' : Pipeline} {e : Pipeline.Ev}
    (hne : e ≠ .armRecv) (hs : Pipeline.step p e = some p') :
    p'.armed = p.armed := by
  cases e with
  | armRecv => exact absurd rfl hne
  | send e => exact (sendStep_fields hs).1
  | recv e => exact (recvStep_fields hs).1
  | landStream _ => exact (landStream_fields hs).1
  | reclaim | reseatSrcStaging | reseatDstStaging =>
    simp only [Pipeline.step, Pipeline.reclaim, Pipeline.reseatSrcStaging,
      Pipeline.reseatDstStaging] at hs
    split at hs
    · injection hs with h; subst h; rfl
    · cases hs

theorem pipeline_step_recv_hasStaging_false {p p' : Pipeline} {e : Pipeline.Ev}
    (h : Pipeline.Inv p) (hst : p.recv.life.hasStaging = false)
    (hs : Pipeline.step p e = some p') :
    p'.recv.life.hasStaging = false := by
  have hinv' := Pipeline.step_inv h hs
  have hdone : p.recv.life.done = true := h.recvInv.life.done_of_released hst
  have hdone' : p'.recv.life.done = true := by
    cases e with
    | recv e => exact Pipeline.recv_step_done_mono (recvStep_fields hs).2 hdone
    | send e => rw [(sendStep_fields hs).2]; exact hdone
    | armRecv | reclaim | reseatSrcStaging | reseatDstStaging =>
      simp only [Pipeline.step, Pipeline.armRecv, Pipeline.reclaim,
        Pipeline.reseatSrcStaging, Pipeline.reseatDstStaging] at hs
      split at hs <;> (cases hs; try exact hdone)
    | landStream _ => rw [(landStream_fields hs).2]; exact hdone
  rw [hinv'.recvInv.life.staging, hdone']; rfl

theorem pipeline_step_recv_published_eq_some {p p' : Pipeline} {e : Pipeline.Ev} {b : Bool}
    (h : Pipeline.Inv p) (hp : p.recv.published = some b) (hs : Pipeline.step p e = some p') :
    p'.recv.published = some b :=
  (Pipeline.dstHbm_quiet h (by simp [hp]) hs).2.1.trans hp

private theorem all_take_getElem? {α : Type} {l : List α} {n i : Nat} {a : α} {f : α → Bool}
    (hall : (l.take n).all f = true) (hi : i < n) (hg : l[i]? = some a) : f a = true := by
  have htake : (l.take n)[i]? = some a := by simp [hi, hg]
  exact List.all_eq_true.mp hall a (getElem?_mem htake)

private theorem syncSenderExposure_fields (s : CoordChainState) :
    let s' := s.syncSenderExposure
    s'.winIdx = s.winIdx ∧ s'.winPhase = s.winPhase ∧
    s'.transferStatus = s.transferStatus ∧
    s'.winSrcUnits = s.winSrcUnits ∧ s'.dstStates = s.dstStates := by
  unfold CoordChainState.syncSenderExposure
  split <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩

private theorem abortWindow_fields (stage : Nat) (s : CoordChainState) :
    let s' := s.abortWindow stage
    s'.winIdx = s.winIdx ∧ s'.winPhase = .aborted ∧ s'.transferStatus = .failed ∧
    s'.winSrcUnits = s.winSrcUnits ∧ s'.dstStates = s.dstStates := by
  dsimp only [CoordChainState.abortWindow]
  exact syncSenderExposure_fields _

/-! ## `CoordPipe` (`CoordChainState × List Pipeline`) -/

/-- Synchronized state pairing a multi-window reshard coordinator chain with
`K` initially unarmed `Reshard.Pipeline` instances (one per window). -/
structure CoordPipeState where
  coord : CoordChainState
  windows : List Pipeline
  deriving Repr, DecidableEq

/-- Events of `CoordPipe`. -/
inductive CoordPipeEv where
  /-- Coordinator/registry transition; `finishWindowArm` entering `.dispatching`
  arms the current window's pipeline, and `settleDispatchedRecv` requires all
  previously dispatched windows to have released receiver staging. -/
  | coordStep (e : ChainEv)
  /-- Window `w` takes a non-`.armRecv` pipeline step with `wroteReleased` check. -/
  | winStep (w : Nat) (e : Pipeline.Ev)
  deriving Repr, DecidableEq

/-- Number of windows already dispatched by the coordinator. -/
def dispatchedCount (c : CoordChainState) : Nat :=
  if c.transferStatus == .completed then c.winSrcUnits.length else c.winIdx

namespace CoordPipe

def init (allSrcs : List Nat) (winSrcs : List (List Nat)) (dsts : List Nat)
    (owner maxAtt : Nat) (ranks peerCounts : List Nat) : CoordPipeState :=
  { coord := CoordChainState.init allSrcs winSrcs dsts owner maxAtt
    windows := List.replicate winSrcs.length (Pipeline.initUnarmed ranks peerCounts) }

def step (st : CoordPipeState) : CoordPipeEv → Option CoordPipeState
  | .coordStep e =>
    match CoordChainState.step st.coord e with
    | none => none
    | some c' =>
      match e with
      | .finishWindowArm =>
        if c'.winPhase == .dispatching then
          match st.windows[st.coord.winIdx]? with
          | none => none
          | some p =>
            (Pipeline.step p .armRecv).map fun p' =>
              { coord := c', windows := st.windows.set st.coord.winIdx p' }
        else
          some { st with coord := c' }
      | .settleDispatchedRecv _ =>
        if (st.windows.take (dispatchedCount st.coord)).all
            (fun p => !p.recv.life.hasStaging) then
          some { st with coord := c' }
        else
          none
      | _ => some { st with coord := c' }
  | .winStep w e =>
    match e with
    | .armRecv => none
    | e =>
      match st.windows[w]? with
      | none => none
      | some p =>
        (Pipeline.step p e).map fun p' =>
          let ws' := st.windows.set w p'
          if !Pipeline.isRecycleEv e && Pipeline.wroteReleased p p' then
            { st with windows := ws'.map Pipeline.corruptBuffers }
          else
            { st with windows := ws' }

def sys (allSrcs : List Nat) (winSrcs : List (List Nat)) (dsts : List Nat)
    (owner maxAtt : Nat) (ranks peerCounts : List Nat) :
    System CoordPipeState CoordPipeEv :=
  ⟨init allSrcs winSrcs dsts owner maxAtt ranks peerCounts, step⟩

end CoordPipe

structure CoordPipeInv (ranks peerCounts : List Nat) (st : CoordPipeState) : Prop where
  coordInv : CoordChainInv st.coord
  valid : Pipeline.validConfig ranks peerCounts = true
  len_eq : st.windows.length = st.coord.winSrcUnits.length
  wins_inv : ∀ p ∈ st.windows, Pipeline.Inv p ∧ p.numPools = ranks.length
  unarmed_before_dispatch : ∀ w p, st.windows[w]? = some p →
    (st.coord.winIdx < w ∨
      (w = st.coord.winIdx ∧ (st.coord.winPhase = .idle ∨ st.coord.winPhase = .arming))) →
    p.armed = false
  armed_once_dispatched : ∀ w p, st.windows[w]? = some p →
    (w < st.coord.winIdx ∨
      (w = st.coord.winIdx ∧ (st.coord.winPhase = .dispatching ∨ st.coord.winPhase = .succeeded))) →
    p.armed = true
  prev_staging_released : ∀ d ∈ st.coord.dstStates, d.prevSessionActive = false →
    ∀ w < dispatchedCount st.coord, ∀ p, st.windows[w]? = some p →
      p.recv.life.hasStaging = false

private theorem coordPipe_init_inv {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true) :
    CoordPipeInv ranks peerCounts
      (CoordPipe.init allSrcs winSrcs dsts owner maxAtt ranks peerCounts) where
  coordInv := init_coordChainInv hcfg
  valid := hvalid
  len_eq := by simp [CoordPipe.init, CoordChainState.init]
  wins_inv := by
    intro p hp
    simp only [CoordPipe.init, List.mem_replicate] at hp
    rw [hp.2]
    exact ⟨Pipeline.inv_initUnarmed hvalid, rfl⟩
  unarmed_before_dispatch := by
    intro w p hp _
    simp only [CoordPipe.init, List.getElem?_replicate] at hp
    split at hp
    · cases hp; rfl
    · cases hp
  armed_once_dispatched := by
    intro _ _ _ h
    simp only [CoordPipe.init, CoordChainState.init] at h
    rcases h with hlt | ⟨_, hph | hph⟩
    · exact absurd hlt (Nat.not_lt_zero _)
    · cases hph
    · cases hph
  prev_staging_released := by
    intro _ _ _ w hw _ _
    exact absurd hw (Nat.not_lt_zero _)

private theorem coordPipe_winStep_inv {ranks peerCounts : List Nat}
    {st st' : CoordPipeState} {w : Nat} {e : Pipeline.Ev}
    (h : CoordPipeInv ranks peerCounts st)
    (hs : CoordPipe.step st (.winStep w e) = some st') :
    CoordPipeInv ranks peerCounts st' := by
  cases e with
  | armRecv => cases hs
  | send _ | recv _ | landStream _ | reclaim | reseatSrcStaging | reseatDstStaging =>
    dsimp only [CoordPipe.step] at hs
    cases hget : st.windows[w]? with
    | none => rw [hget] at hs; cases hs
    | some p =>
      rw [hget] at hs
      obtain ⟨p', hp', hs'⟩ := Option.map_eq_some_iff.mp hs
      have ⟨hpinv, hpn⟩ := h.wins_inv p (getElem?_mem hget)
      have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hp'
      simp only [hwf, Bool.false_eq_true, ↓reduceIte] at hs'
      subst hs'
      have harm_eq : p'.armed = p.armed :=
        pipeline_step_armed_eq (by intro hc; cases hc) hp'
      refine ⟨h.coordInv, h.valid, by simpa using h.len_eq, ?_, ?_, ?_, ?_⟩
      · intro x hx
        rcases mem_set_cases hx with rfl | hx
        · exact ⟨Pipeline.step_inv hpinv hp', (Pipeline.step_numPools hp').trans hpn⟩
        · exact h.wins_inv x hx
      · intro j q hq hcond
        by_cases hjw : j = w
        · subst hjw
          rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hq
          subst hq; rw [harm_eq]; exact h.unarmed_before_dispatch j p hget hcond
        · rw [List.getElem?_set_ne (Ne.symm hjw)] at hq
          exact h.unarmed_before_dispatch j q hq hcond
      · intro j q hq hcond
        by_cases hjw : j = w
        · subst hjw
          rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hq
          subst hq; rw [harm_eq]; exact h.armed_once_dispatched j p hget hcond
        · rw [List.getElem?_set_ne (Ne.symm hjw)] at hq
          exact h.armed_once_dispatched j q hq hcond
      · intro d hd hprev j hj q hq
        by_cases hjw : j = w
        · subst hjw
          rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hq
          subst hq
          exact pipeline_step_recv_hasStaging_false hpinv
            (h.prev_staging_released d hd hprev j hj p hget) hp'
        · rw [List.getElem?_set_ne (Ne.symm hjw)] at hq
          exact h.prev_staging_released d hd hprev j hj q hq

private theorem coordPipe_finishWindowArm_inv {ranks peerCounts : List Nat}
    {st st' : CoordPipeState} {c' : CoordChainState}
    (h : CoordPipeInv ranks peerCounts st)
    (hc : CoordChainState.step st.coord .finishWindowArm = some c')
    (hs : (if c'.winPhase == .dispatching then
      match st.windows[st.coord.winIdx]? with
      | none => none
      | some p => (Pipeline.step p .armRecv).map fun p' =>
          { coord := c', windows := st.windows.set st.coord.winIdx p' }
      else some { st with coord := c' }) = some st') :
    CoordPipeInv ranks peerCounts st' := by
  have hcInv' := step_preserves_coordChainInv h.coordInv hc
  dsimp only [CoordChainState.step] at hc
  split at hc; · cases hc
  rename_i hg
  simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, Decidable.not_not] at hg
  split at hc; · cases hc
  have hwin_eq : dispatchedCount st.coord = st.coord.winIdx := by
    simp [dispatchedCount, hg.1]
  split at hc
  · injection hc with hc'; subst hc'
    simp only [beq_self_eq_true, ↓reduceIte] at hs
    cases hget : st.windows[st.coord.winIdx]? with
    | none => rw [hget] at hs; cases hs
    | some p =>
      rw [hget] at hs
      obtain ⟨p', hp', hs'⟩ := Option.map_eq_some_iff.mp hs
      subst hs'
      have ⟨hpinv, hpn⟩ := h.wins_inv p (getElem?_mem hget)
      have hp'_armed : p'.armed = true := by
        dsimp only [Pipeline.step, Pipeline.armRecv] at hp'
        split at hp'; · injection hp' with h'; subst h'; rfl
        · cases hp'
      refine ⟨hcInv', h.valid, by simpa using h.len_eq, ?_, ?_, ?_, ?_⟩
      · intro x hx
        rcases mem_set_cases hx with rfl | hx
        · exact ⟨Pipeline.step_inv hpinv hp', (Pipeline.step_numPools hp').trans hpn⟩
        · exact h.wins_inv x hx
      · intro j q hq hcond
        have hne : j ≠ st.coord.winIdx := by
          rcases hcond with hlt | ⟨_, hph | hph⟩
          · exact Nat.ne_of_gt hlt
          · cases hph
          · cases hph
        rw [List.getElem?_set_ne (Ne.symm hne)] at hq
        exact h.unarmed_before_dispatch j q hq (Or.inl (by
          rcases hcond with hlt | ⟨_, hph | hph⟩
          · exact hlt
          · cases hph
          · cases hph))
      · intro j q hq hcond
        by_cases hji : j = st.coord.winIdx
        · subst hji
          rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hq
          subst hq; exact hp'_armed
        · rw [List.getElem?_set_ne (Ne.symm hji)] at hq
          rcases hcond with hlt | ⟨heq, _⟩
          · exact h.armed_once_dispatched j q hq (Or.inl hlt)
          · exact absurd heq hji
      · intro d hd hprev j hj q hq
        have hj' : j < st.coord.winIdx := by simpa [dispatchedCount, hg.1] using hj
        rw [List.getElem?_set_ne (Ne.symm (Nat.ne_of_lt hj'))] at hq
        exact h.prev_staging_released d hd hprev j (hwin_eq.symm ▸ hj') q hq
  · injection hc with hc'; subst hc'
    have ⟨hidx, hph, hst_, hws, hds⟩ := abortWindow_fields 1 st.coord
    simp only [hph, reduceCtorEq, beq_iff_eq, ↓reduceIte, Option.some.injEq] at hs
    subst hs
    refine ⟨hcInv', h.valid, hws ▸ h.len_eq, h.wins_inv, ?_, ?_, ?_⟩
    · intro j q hq hcond
      rcases hcond with hlt | ⟨_, h' | h'⟩
      · exact h.unarmed_before_dispatch j q hq (Or.inl (hidx ▸ hlt))
      · rw [hph] at h'; cases h'
      · rw [hph] at h'; cases h'
    · intro j q hq hcond
      rcases hcond with hlt | ⟨_, h' | h'⟩
      · exact h.armed_once_dispatched j q hq (Or.inl (hidx ▸ hlt))
      · rw [hph] at h'; cases h'
      · rw [hph] at h'; cases h'
    · intro d hd hprev j hj q hq
      have hdc : dispatchedCount (st.coord.abortWindow 1) = dispatchedCount st.coord := by
        rw [hwin_eq]; simp [dispatchedCount, hst_, hidx]
      exact h.prev_staging_released d (hds ▸ hd) hprev j (hdc ▸ hj) q hq

private theorem coordPipe_finishWindowSend_inv {ranks peerCounts : List Nat}
    {st : CoordPipeState} {c' : CoordChainState}
    (h : CoordPipeInv ranks peerCounts st)
    (hc : CoordChainState.step st.coord .finishWindowSend = some c') :
    CoordPipeInv ranks peerCounts { st with coord := c' } := by
  have hcInv' := step_preserves_coordChainInv h.coordInv hc
  have hall := h.coordInv.toSafe.allArmedWhileDispatching
  dsimp only [CoordChainState.step] at hc
  split at hc; · cases hc
  rename_i hg
  simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, Decidable.not_not] at hg
  split at hc; · cases hc
  have hwin_eq : dispatchedCount st.coord = st.coord.winIdx := by
    simp [dispatchedCount, hg.1]
  split at hc
  · injection hc with hc'; subst hc'
    have ⟨hidx, hph, hst_, hws, hds⟩ := abortWindow_fields 2 st.coord
    refine ⟨hcInv', h.valid, hws ▸ h.len_eq, h.wins_inv, ?_, ?_, ?_⟩
    · intro j q hq hcond
      rcases hcond with hlt | ⟨_, h' | h'⟩
      · exact h.unarmed_before_dispatch j q hq (Or.inl (hidx ▸ hlt))
      · rw [hph] at h'; cases h'
      · rw [hph] at h'; cases h'
    · intro j q hq hcond
      rcases hcond with hlt | ⟨_, h' | h'⟩
      · exact h.armed_once_dispatched j q hq (Or.inl (hidx ▸ hlt))
      · rw [hph] at h'; cases h'
      · rw [hph] at h'; cases h'
    · intro d hd hprev j hj q hq
      have hdc : dispatchedCount (st.coord.abortWindow 2) = dispatchedCount st.coord := by
        rw [hwin_eq]; simp [dispatchedCount, hst_, hidx]
      exact h.prev_staging_released d (hds ▸ hd) hprev j (hdc ▸ hj) q hq
  · have hallTrue : ∀ d ∈ st.coord.dstStates, d.curWinArmed = true := hall hg.2
    split at hc
    · injection hc with hc'; subst hc'
      refine ⟨hcInv', h.valid, h.len_eq, h.wins_inv, ?_, ?_, ?_⟩
      · intro j q hq hcond
        rcases hcond with hlt | ⟨heq, _⟩
        · exact h.unarmed_before_dispatch j q hq (Or.inl (by dsimp at hlt; omega))
        · exact h.unarmed_before_dispatch j q hq (Or.inl (by dsimp at heq; omega))
      · intro j q hq hcond
        rcases hcond with hlt | ⟨_, h' | h'⟩
        · dsimp at hlt
          by_cases hje : j = st.coord.winIdx
          · exact h.armed_once_dispatched j q hq (Or.inr ⟨hje, Or.inl hg.2⟩)
          · exact h.armed_once_dispatched j q hq (Or.inl (by omega))
        · cases h'
        · cases h'
      · intro d hd hprev
        obtain ⟨d0, hd0, rfl⟩ := List.mem_map.mp hd
        simp [hallTrue d0 hd0] at hprev
    · injection hc with hc'; subst hc'
      refine ⟨hcInv', h.valid, h.len_eq, h.wins_inv, ?_, ?_, ?_⟩
      · intro j q hq hcond
        rcases hcond with hlt | ⟨_, h' | h'⟩
        · exact h.unarmed_before_dispatch j q hq (Or.inl hlt)
        · cases h'
        · cases h'
      · intro j q hq hcond
        rcases hcond with hlt | ⟨heq, _⟩
        · exact h.armed_once_dispatched j q hq (Or.inl hlt)
        · exact h.armed_once_dispatched j q hq (Or.inr ⟨heq, Or.inl hg.2⟩)
      · intro d hd hprev
        obtain ⟨d0, hd0, rfl⟩ := List.mem_map.mp hd
        simp [hallTrue d0 hd0] at hprev

private theorem coordPipe_settleDispatchedRecv_inv {ranks peerCounts : List Nat}
    {st st' : CoordPipeState} {c' : CoordChainState} {dstUnit : Nat}
    (h : CoordPipeInv ranks peerCounts st)
    (hc : CoordChainState.step st.coord (.settleDispatchedRecv dstUnit) = some c')
    (hs : (if (st.windows.take (dispatchedCount st.coord)).all
      (fun p => !p.recv.life.hasStaging) then some { st with coord := c' } else none) =
      some st') :
    CoordPipeInv ranks peerCounts st' := by
  have hcInv' := step_preserves_coordChainInv h.coordInv hc
  split at hs
  · rename_i hrel
    injection hs with hs'; subst hs'
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    injection hc with hc'; subst hc'
    refine ⟨hcInv', h.valid, h.len_eq, h.wins_inv,
      h.unarmed_before_dispatch, h.armed_once_dispatched, ?_⟩
    intro _ _ _ j hj q hq
    have hnot : (!q.recv.life.hasStaging) = true :=
      all_take_getElem? (l := st.windows) (f := fun p => !p.recv.life.hasStaging) hrel hj hq
    simpa using hnot
  · cases hs

private theorem otherCoordStep_fields {c c' : CoordChainState} {e : ChainEv}
    (hc : CoordChainState.step c e = some c')
    (hnot : match e with
      | .finishWindowArm | .finishWindowSend | .settleDispatchedRecv _ => False
      | _ => True) :
    c'.winIdx = c.winIdx ∧
    c'.winSrcUnits = c.winSrcUnits ∧
    (∀ d' ∈ c'.dstStates, d'.prevSessionActive = false →
      ∃ d ∈ c.dstStates, d.prevSessionActive = false) ∧
    (c'.winPhase = c.winPhase ∨ (c.winPhase = .idle ∧ c'.winPhase = .arming) ∨
      c'.winPhase = .aborted) ∧
    dispatchedCount c' = dispatchedCount c := by
  cases e with
  | finishWindowArm | finishWindowSend | settleDispatchedRecv _ => exact hnot.elim
  | registerProducer _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hc
    exact ⟨rfl, rfl, fun d hd hp => ⟨d, hd, hp⟩, Or.inl rfl, rfl⟩
  | startChainCoordination =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    rename_i hg
    simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hg
    injection hc with hc'; subst hc'
    exact ⟨rfl, rfl, fun d hd hp => ⟨d, hd, hp⟩, Or.inl rfl, by simp [dispatchedCount, hg]⟩
  | startWindowPlan _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    rename_i hg
    simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, Decidable.not_not] at hg
    cases hreg : Registry.RegGen.step c.reg (.lookupAndClaim c.claimOwner c.allSrcUnits) with
    | none =>
      simp only [hreg] at hc; injection hc with hc'; subst hc'
      have ⟨hi, hp, hst_, hw, hd⟩ := abortWindow_fields 0 c
      exact ⟨hi, hw, fun d hdm hpr => ⟨d, hd ▸ hdm, hpr⟩, Or.inr (Or.inr hp),
        by simp [dispatchedCount, hg.1, hst_, hi]⟩
    | some regClaimed =>
      simp only [hreg] at hc
      split at hc
      · injection hc with hc'; subst hc'
        have hf := syncSenderExposure_fields
          { c with reg := regClaimed, winPhase := .arming, armAttempts := 0,
                   armResults := [], sendResults := [] }
        exact ⟨hf.1, hf.2.2.2.1, fun d hdm hpr => ⟨d, hf.2.2.2.2 ▸ hdm, hpr⟩,
          Or.inr (Or.inl ⟨hg.2, hf.2.1⟩), by
            dsimp only [dispatchedCount]; rw [hf.2.2.1, hg.1]
            simp only [reduceCtorEq, beq_iff_eq, ↓reduceIte]; rw [← hg.1]; exact hf.1⟩
      · injection hc with hc'; subst hc'
        have ⟨hi, hp, hst_, hw, hd⟩ := abortWindow_fields 0 { c with reg := regClaimed }
        exact ⟨hi, hw, fun d hdm hpr => ⟨d, hd ▸ hdm, hpr⟩, Or.inr (Or.inr hp), by
          dsimp only [dispatchedCount]; rw [hst_, hg.1]; simp only [reduceCtorEq, beq_iff_eq, ↓reduceIte]; exact hi⟩
  | armDstResult _ _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    split at hc; · cases hc
    split at hc; · cases hc
    injection hc with hc'; subst hc'
    refine ⟨rfl, rfl, ?_, Or.inl rfl, rfl⟩
    intro d' hd' hprev
    obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hd'
    split at hprev
    · exact ⟨d, hd, hprev⟩
    · exact ⟨d, hd, hprev⟩
  | retryBusyArm =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    split at hc; · cases hc
    injection hc with hc'; subst hc'
    exact ⟨rfl, rfl, fun d hd hp => ⟨d, hd, hp⟩, Or.inl rfl, rfl⟩
  | sendSrcResult _ _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    split at hc; · cases hc
    injection hc with hc'; subst hc'
    refine let hf := syncSenderExposure_fields _; ⟨hf.1, hf.2.2.2.1,
      fun d hdm hpr => ⟨d, hf.2.2.2.2 ▸ hdm, hpr⟩, Or.inl hf.2.1, ?_⟩
    simp only [dispatchedCount, hf.2.2.1, hf.1, hf.2.2.2.1]
  | senderVoteComplete _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hc
    refine let hf := syncSenderExposure_fields _; ⟨hf.1, hf.2.2.2.1,
      fun d hdm hpr => ⟨d, hf.2.2.2.2 ▸ hdm, hpr⟩, Or.inl hf.2.1, ?_⟩
    simp only [dispatchedCount, hf.2.2.1, hf.1, hf.2.2.2.1]
  | cancelIfUnclaimed =>
    dsimp only [CoordChainState.step] at hc
    obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hc
    refine let hf := syncSenderExposure_fields _; ⟨hf.1, hf.2.2.2.1,
      fun d hdm hpr => ⟨d, hf.2.2.2.2 ▸ hdm, hpr⟩, Or.inl hf.2.1, ?_⟩
    simp only [dispatchedCount, hf.2.2.1, hf.1, hf.2.2.2.1]

private theorem coordPipe_step_inv {ranks peerCounts : List Nat}
    {st st' : CoordPipeState} {ev : CoordPipeEv}
    (h : CoordPipeInv ranks peerCounts st)
    (hs : CoordPipe.step st ev = some st') :
    CoordPipeInv ranks peerCounts st' := by
  cases ev with
  | winStep _ _ => exact coordPipe_winStep_inv h hs
  | coordStep e =>
    dsimp only [CoordPipe.sys, CoordPipe.step] at hs
    cases hc : CoordChainState.step st.coord e with
    | none => rw [hc] at hs; cases hs
    | some c' =>
      rw [hc] at hs
      cases e with
      | finishWindowArm => exact coordPipe_finishWindowArm_inv h hc hs
      | finishWindowSend =>
        dsimp only at hs; injection hs with hs'; subst hs'
        exact coordPipe_finishWindowSend_inv h hc
      | settleDispatchedRecv _ => exact coordPipe_settleDispatchedRecv_inv h hc hs
      | registerProducer _ | startChainCoordination | startWindowPlan _
      | armDstResult _ _ | retryBusyArm | sendSrcResult _ _
      | senderVoteComplete _ | cancelIfUnclaimed =>
        dsimp only at hs; injection hs with hs'; subst hs'
        have hcInv' := step_preserves_coordChainInv h.coordInv hc
        have hkeep := otherCoordStep_fields hc trivial
        refine ⟨hcInv', h.valid, hkeep.2.1 ▸ h.len_eq, h.wins_inv, ?_, ?_, ?_⟩
        · intro j q hq hcond
          rcases hcond with hlt | ⟨heq, hph⟩
          · exact h.unarmed_before_dispatch j q hq (Or.inl (hkeep.1 ▸ hlt))
          · rcases hkeep.2.2.2.1 with hsame | ⟨hidle, _⟩ | hab
            · exact h.unarmed_before_dispatch j q hq (Or.inr ⟨hkeep.1 ▸ heq, hsame ▸ hph⟩)
            · exact h.unarmed_before_dispatch j q hq (Or.inr ⟨hkeep.1 ▸ heq, Or.inl hidle⟩)
            · rcases hph with h' | h' <;> (rw [hab] at h'; cases h')
        · intro j q hq hcond
          rcases hcond with hlt | ⟨heq, hph⟩
          · exact h.armed_once_dispatched j q hq (Or.inl (hkeep.1 ▸ hlt))
          · rcases hkeep.2.2.2.1 with hsame | ⟨_, harm⟩ | hab
            · exact h.armed_once_dispatched j q hq (Or.inr ⟨hkeep.1 ▸ heq, hsame ▸ hph⟩)
            · rcases hph with h' | h' <;> (rw [harm] at h'; cases h')
            · rcases hph with h' | h' <;> (rw [hab] at h'; cases h')
        · intro d hd hprev j hj q hq
          obtain ⟨d0, hd0, hprev0⟩ := hkeep.2.2.1 d hd hprev
          exact h.prev_staging_released d0 hd0 hprev0 j (hkeep.2.2.2.2 ▸ hj) q hq

private theorem syncSenderExposure_const (s : CoordChainState) :
    s.syncSenderExposure.allSrcUnits = s.allSrcUnits ∧
    s.syncSenderExposure.claimOwner = s.claimOwner := by
  unfold CoordChainState.syncSenderExposure
  split <;> exact ⟨rfl, rfl⟩

private theorem abortWindow_const (stage : Nat) (s : CoordChainState) :
    (s.abortWindow stage).allSrcUnits = s.allSrcUnits ∧
    (s.abortWindow stage).claimOwner = s.claimOwner :=
  syncSenderExposure_const _

private theorem coordChain_step_const {c c' : CoordChainState} {e : ChainEv}
    (hc : CoordChainState.step c e = some c') :
    c'.allSrcUnits = c.allSrcUnits ∧ c'.claimOwner = c.claimOwner := by
  cases e with
  | registerProducer _ | senderVoteComplete _ | cancelIfUnclaimed =>
    dsimp only [CoordChainState.step] at hc
    repeat' (first
      | exact (by obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hc; exact syncSenderExposure_const _)
      | exact (by obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hc; exact ⟨rfl, rfl⟩)
      | (split at hc; · cases hc))
  | startWindowPlan _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    cases hreg : Registry.RegGen.step c.reg (.lookupAndClaim c.claimOwner c.allSrcUnits) with
    | none => simp only [hreg] at hc; injection hc with hc'; subst hc'; exact abortWindow_const _ _
    | some regClaimed =>
      simp only [hreg] at hc
      split at hc
      · injection hc with hc'; subst hc'; exact syncSenderExposure_const _
      · injection hc with hc'; subst hc'; exact abortWindow_const _ _
  | sendSrcResult _ _ =>
    dsimp only [CoordChainState.step] at hc
    split at hc; · cases hc
    split at hc; · cases hc
    injection hc with hc'; subst hc'; exact syncSenderExposure_const _
  | finishWindowArm | finishWindowSend =>
    dsimp only [CoordChainState.step] at hc
    repeat' (first
      | (injection hc with hc'; subst hc'; first | exact abortWindow_const _ _ | exact ⟨rfl, rfl⟩)
      | (split at hc; · cases hc)
      | split at hc)
  | startChainCoordination | armDstResult _ _ | retryBusyArm | settleDispatchedRecv _ =>
    dsimp only [CoordChainState.step] at hc
    repeat' (first
      | (injection hc with hc'; subst hc'; exact ⟨rfl, rfl⟩)
      | (split at hc; · cases hc))

private theorem coordPipe_const_fields {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    {st : CoordPipeState}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st) :
    st.coord.allSrcUnits = allSrcs ∧ st.coord.claimOwner = owner := by
  refine (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).reachable_induction
    (P := fun s => s.coord.allSrcUnits = allSrcs ∧ s.coord.claimOwner = owner)
    ⟨rfl, rfl⟩ (fun s ev s' hinv hs => ?_) hr
  cases ev with
  | winStep w e =>
    cases e with
    | armRecv => cases hs
    | send _ | recv _ | landStream _ | reclaim | reseatSrcStaging | reseatDstStaging =>
      dsimp only [CoordPipe.sys, CoordPipe.step] at hs
      cases hget : s.windows[w]? with
      | none => rw [hget] at hs; cases hs
      | some _ =>
        rw [hget] at hs
        obtain ⟨_, _, hs'⟩ := Option.map_eq_some_iff.mp hs
        split at hs' <;> (subst hs'; exact hinv)
  | coordStep e =>
    dsimp only [CoordPipe.sys, CoordPipe.step] at hs
    cases hc : CoordChainState.step s.coord e with
    | none => rw [hc] at hs; cases hs
    | some c' =>
      have ⟨hs1, hs2⟩ := coordChain_step_const hc
      have hceq : s'.coord = c' := by
        rw [hc] at hs
        cases e with
        | finishWindowArm =>
          dsimp only at hs
          split at hs
          · cases hget : s.windows[s.coord.winIdx]? with
            | none => rw [hget] at hs; cases hs
            | some _ =>
              rw [hget] at hs
              obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs; rfl
          · injection hs with hs'; subst hs'; rfl
        | settleDispatchedRecv _ =>
          dsimp only at hs
          split at hs
          · injection hs with hs'; subst hs'; rfl
          · cases hs
        | registerProducer _ | startChainCoordination | startWindowPlan _
        | armDstResult _ _ | retryBusyArm | sendSrcResult _ _
        | finishWindowSend | senderVoteComplete _ | cancelIfUnclaimed =>
          dsimp only at hs; injection hs with hs'; subst hs'; rfl
      exact ⟨hceq ▸ hs1.trans hinv.1, hceq ▸ hs2.trans hinv.2⟩

theorem coordPipe_reachable_inv {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : CoordPipeState}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st) :
    CoordPipeInv ranks peerCounts st :=
  (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).reachable_induction
    (coordPipe_init_inv hcfg hvalid) (fun _ _ _ hi hs => coordPipe_step_inv hi hs) hr

/-- **Arm-before-push across coordinator and data plane:** any window not yet
dispatched stays unarmed (`p.armed = false`), so `Pipeline.NoUnarmedPush` blocks
sender D2H/push and receiver H2D. -/
theorem coordPipe_no_unarmed_push {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : CoordPipeState} {w : Nat} {p : Pipeline}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st)
    (hp : st.windows[w]? = some p)
    (hpre : st.coord.winIdx < w ∨
      (w = st.coord.winIdx ∧ (st.coord.winPhase = .idle ∨ st.coord.winPhase = .arming))) :
    p.armed = false ∧ Pipeline.NoUnarmedPush p := by
  have hinv := coordPipe_reachable_inv hcfg hvalid hr
  have harm := hinv.unarmed_before_dispatch w p hp hpre
  exact ⟨harm, (Pipeline.inv_safe (hinv.wins_inv p (getElem?_mem hp)).1).2.2.2.2.2.2.1⟩

/-- **Armed and claimed while dispatching:** when a window enters `.dispatching`,
its pipeline is armed, every destination receiver is armed, the registry claim
is held by `owner`, and no active sender is exposed. -/
theorem coordPipe_all_armed_and_claimed_while_dispatching
    {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : CoordPipeState}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st)
    (hin : st.coord.transferStatus = .inProgress)
    (hdisp : st.coord.winPhase = .dispatching) :
    (∃ p, st.windows[st.coord.winIdx]? = some p ∧ p.armed = true) ∧
    (∀ d ∈ st.coord.dstStates, d.curWinArmed = true) ∧
    st.coord.reg.claimedUnits = some allSrcs ∧
    st.coord.reg.claimOwners = [owner] ∧
    st.coord.activeSenderExposed = false := by
  have hinv := coordPipe_reachable_inv hcfg hvalid hr
  have ⟨hsrcs, hown⟩ := coordPipe_const_fields hr
  have hsafe := hinv.coordInv.toSafe
  have hlt : st.coord.winIdx < st.windows.length := by
    have hp := hinv.coordInv.phase
    simp only [PhaseShape, hin] at hp
    rcases hp with ⟨_, hidle, _⟩ | ⟨hwi, _⟩
    · rw [hdisp] at hidle; cases hidle
    · rw [hinv.len_eq]; exact hwi
  have hp : st.windows[st.coord.winIdx]? = some st.windows[st.coord.winIdx] :=
    List.getElem?_eq_getElem hlt
  have harm := hinv.armed_once_dispatched st.coord.winIdx _ hp (Or.inr ⟨rfl, Or.inl hdisp⟩)
  have hclaim := hsafe.claimHeldAcrossWindows hin (Or.inl (by simp [hdisp]))
  exact ⟨⟨_, hp, harm⟩, hsafe.allArmedWhileDispatching hdisp, hsrcs ▸ hclaim.1, hown ▸ hclaim.2,
    hsafe.noSenderExposed⟩

/-- **One window staged per destination:** once a destination holds the current
window's receiver arm, every previously dispatched window has released its
receiver staging lease and has zero active pushes or H2D ops. -/
theorem coordPipe_one_window_staged {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : CoordPipeState} {d : ChainDstState} {w : Nat} {p : Pipeline}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st)
    (hd : d ∈ st.coord.dstStates)
    (hcur : d.curWinArmed = true)
    (hw : w < dispatchedCount st.coord)
    (hp : st.windows[w]? = some p) :
    p.recv.life.hasStaging = false ∧ p.recv.pushes = 0 ∧ Recv.poolOps p.recv.pools = 0 := by
  have hinv := coordPipe_reachable_inv hcfg hvalid hr
  have hprev : d.prevSessionActive = false := by
    cases hb : d.prevSessionActive
    · rfl
    · have := hinv.coordInv.oneLease d hd hb; rw [hcur] at this; cases this
  have hst := hinv.prev_staging_released d hd hprev w hw p hp
  have hss := (Pipeline.inv_safe (hinv.wins_inv p (getElem?_mem hp)).1).2.2.2.2.1.2 hst
  exact ⟨hst, hss.1, hss.2⟩

/-- **Window KV data integrity under `CoordPipe`:** any published-OK window holds
`Pipeline.good ranks.length`. -/
theorem coordPipe_data_correct {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : CoordPipeState} {w : Nat} {p : Pipeline}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st)
    (hp : st.windows[w]? = some p)
    (hpub : p.recv.published = some true) :
    p.dstHbm = Pipeline.good ranks.length := by
  have hinv := coordPipe_reachable_inv hcfg hvalid hr
  have ⟨hpinv, hpn⟩ := hinv.wins_inv p (getElem?_mem hp)
  rw [← hpn]; exact (Pipeline.inv_safe hpinv).1 hpub

private theorem coordPipe_runFrom_quiet {ranks peerCounts : List Nat} {w : Nat} :
    ∀ (evs : List CoordPipeEv) {st st' : CoordPipeState} {p : Pipeline},
      CoordPipeInv ranks peerCounts st →
      st.windows[w]? = some p → p.recv.published = some true →
      evs.foldlM CoordPipe.step st = some st' →
      ∃ p', st'.windows[w]? = some p' ∧ p'.dstHbm = p.dstHbm
  | [], _, _, p, _, hp, _, hr => by simp at hr; subst hr; exact ⟨p, hp, rfl⟩
  | ev :: evs, st, st', p, hinv, hp, hpub, hr => by
    simp only [List.foldlM_cons] at hr
    cases hs : CoordPipe.step st ev with
    | none => simp [hs] at hr
    | some st₁ =>
      simp only [hs] at hr
      have hinv₁ := coordPipe_step_inv hinv hs
      have hstep_p : ∃ p₁, st₁.windows[w]? = some p₁ ∧ p₁.dstHbm = p.dstHbm ∧
          p₁.recv.published = some true := by
        cases ev with
        | winStep j e =>
          cases e with
          | armRecv => cases hs
          | send _ | recv _ | landStream _ | reclaim | reseatSrcStaging | reseatDstStaging =>
            dsimp only [CoordPipe.step] at hs
            cases hget : st.windows[j]? with
            | none => rw [hget] at hs; cases hs
            | some pj =>
              rw [hget] at hs
              obtain ⟨pj', hpj', hs'⟩ := Option.map_eq_some_iff.mp hs
              have ⟨hpjinv, _⟩ := hinv.wins_inv pj (getElem?_mem hget)
              have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpjinv hpj'
              simp only [hwf, Bool.false_eq_true, ↓reduceIte] at hs'
              subst hs'
              by_cases hjw : j = w
              · subst hjw; rw [hp, Option.some.injEq] at hget; subst hget
                have hq := Pipeline.dstHbm_quiet hpjinv (by simp [hpub]) hpj'
                exact ⟨pj', List.getElem?_set_self (lt_length_of_getElem?_eq hp),
                  hq.1, hq.2.1.trans hpub⟩
              · exact ⟨p, by rw [List.getElem?_set_ne hjw, hp], rfl, hpub⟩
        | coordStep e =>
          dsimp only [CoordPipe.step] at hs
          cases hc : CoordChainState.step st.coord e with
          | none => rw [hc] at hs; cases hs
          | some c' =>
            rw [hc] at hs
            cases e with
            | finishWindowArm =>
              dsimp only at hs
              split at hs
              · cases hget : st.windows[st.coord.winIdx]? with
                | none => rw [hget] at hs; cases hs
                | some pi =>
                  rw [hget] at hs
                  obtain ⟨pi', hpi', hs'⟩ := Option.map_eq_some_iff.mp hs
                  subst hs'
                  by_cases hwi : st.coord.winIdx = w
                  · subst hwi; rw [hp, Option.some.injEq] at hget; subst hget
                    have ⟨hpiinv, _⟩ := hinv.wins_inv p (getElem?_mem hp)
                    have hq := Pipeline.dstHbm_quiet hpiinv (by simp [hpub]) hpi'
                    exact ⟨pi', List.getElem?_set_self (lt_length_of_getElem?_eq hp),
                      hq.1, hq.2.1.trans hpub⟩
                  · exact ⟨p, by rw [List.getElem?_set_ne hwi, hp], rfl, hpub⟩
              · injection hs with hs'; subst hs'; exact ⟨p, hp, rfl, hpub⟩
            | settleDispatchedRecv _ =>
              dsimp only at hs
              split at hs
              · injection hs with hs'; subst hs'; exact ⟨p, hp, rfl, hpub⟩
              · cases hs
            | registerProducer _ | startChainCoordination | startWindowPlan _
            | armDstResult _ _ | retryBusyArm | sendSrcResult _ _ | finishWindowSend
            | senderVoteComplete _ | cancelIfUnclaimed =>
              dsimp only at hs; injection hs with hs'; subst hs'; exact ⟨p, hp, rfl, hpub⟩
      obtain ⟨p₁, hp₁, hd₁, hpub₁⟩ := hstep_p
      obtain ⟨p', hp', hd'⟩ := coordPipe_runFrom_quiet evs hinv₁ hp₁ hpub₁ hr
      exact ⟨p', hp', hd'.trans hd₁⟩

/-- **Window KV persistence under `CoordPipe`:** once window `w` publishes
`some true`, its `dstHbm` remains `Pipeline.good ranks.length` across every
subsequent `CoordPipe` transition sequence. -/
theorem coordPipe_attention_safe {allSrcs : List Nat} {winSrcs : List (List Nat)}
    {dsts : List Nat} {owner maxAtt : Nat} {ranks peerCounts : List Nat}
    (hcfg : ValidChainCfg allSrcs winSrcs)
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st st' : CoordPipeState} {w : Nat} {p : Pipeline}
    (hr : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).Reachable st)
    (hp : st.windows[w]? = some p)
    (hpub : p.recv.published = some true)
    (evs : List CoordPipeEv)
    (hrun : (CoordPipe.sys allSrcs winSrcs dsts owner maxAtt ranks peerCounts).runFrom st evs =
      some st') :
    ∃ p', st'.windows[w]? = some p' ∧ p'.dstHbm = Pipeline.good ranks.length := by
  have hinv := coordPipe_reachable_inv hcfg hvalid hr
  obtain ⟨p', hp', hd⟩ := coordPipe_runFrom_quiet evs hinv hp hpub hrun
  exact ⟨p', hp', hd.trans (coordPipe_data_correct hcfg hvalid hr hp hpub)⟩

end TpuSyncVerify.Transfer.Reshard.ControlPipeline

import TpuSyncVerify.Transfer.Reshard.MultiRequest
import TpuSyncVerify.Transfer.Reshard.StagingMultiRequest.ArenaInv

/-! # `StagingMultiRequest.Model`: synchronized product of `PoolStaging` and `MultiRequest`

Part of `TpuSyncVerify.Transfer.Reshard.StagingMultiRequest`; the module docstring
and source map live in `StagingMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.Reshard.StagingMultiRequest

open TpuSyncVerify
open TpuSyncVerify.Transfer.Reshard
open TpuSyncVerify.Transfer.Reshard.PoolStaging

/-! ## Pipeline helper lemmas (self-contained) -/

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
    · obtain ⟨_, hr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hr⟩
    · cases hs
  | h2dDone idx _ =>
    dsimp only [Pipeline.recvStep] at hs
    cases hp : p.recv.pools[idx]? with
    | none => rw [hp] at hs; cases hs
    | some _ =>
      rw [hp] at hs
      obtain ⟨_, hr, hs'⟩ := Option.map_eq_some_iff.mp hs
      split at hs' <;> (subst hs'; exact ⟨rfl, hr⟩)
  | pushEnd _ | h2dIssue _ _ | h2dReady _ | cancel | publish =>
    dsimp only [Pipeline.recvStep] at hs
    obtain ⟨_, hr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hr⟩

private theorem landStream_fields {p p' : Pipeline} {p_idx : Nat}
    (hs : Pipeline.landStream p p_idx = some p') :
    p'.armed = p.armed ∧ p'.recv = p.recv := by
  unfold Pipeline.landStream at hs
  split at hs
  · cases h1 : p.landedStreams[p_idx]? with
    | none => simp [h1] at hs
    | some _ =>
      cases h2 : p.sentStreams[p_idx]? with
      | none => simp [h1, h2] at hs
      | some _ =>
        cases h3 : p.wire[p_idx]? with
        | none => simp [h1, h2, h3] at hs
        | some _ =>
          simp only [h1, h2, h3] at hs
          split at hs
          · injection hs with h; subst h; exact ⟨rfl, rfl⟩
          · cases hs
  · cases hs

theorem pipeline_step_armed_true {p p' : Pipeline} {e : Pipeline.Ev}
    (ha : p.armed = true) (hs : Pipeline.step p e = some p') :
    e ≠ .armRecv ∧ p'.armed = true := by
  cases e with
  | armRecv =>
    simp [Pipeline.step, Pipeline.armRecv, ha] at hs
  | send e => exact ⟨(by intro h; cases h), (sendStep_fields hs).1.trans ha⟩
  | recv e => exact ⟨(by intro h; cases h), (recvStep_fields hs).1.trans ha⟩
  | landStream _ => exact ⟨(by intro h; cases h), (landStream_fields hs).1.trans ha⟩
  | reclaim | reseatSrcStaging | reseatDstStaging =>
    refine ⟨(by intro h; cases h), ?_⟩
    simp only [Pipeline.step, Pipeline.reclaim, Pipeline.reseatSrcStaging,
      Pipeline.reseatDstStaging] at hs
    split at hs
    · injection hs with h; subst h; exact ha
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

/-! ## Synchronized state & transition system (`StagingMulti`) -/

/-- One transfer in the bounded-staging multi-request system, pairing its
`PoolStaging` registration identity `(uuid, blocks)` with its `Pipeline` state
and whether `CompleteReadWithDetails` has retired its receive lease. -/
structure StagedTransfer where
  uuid : Nat
  blocks : List Nat
  pipe : Pipeline
  recvRetired : Bool := false
  deriving Repr, DecidableEq

/-- Composed state pairing `PoolStaging.RegState` with all started reshard
transfers `reqs`. -/
structure StagingMultiState where
  ranks : List Nat
  peerCounts : List Nat
  reg : PoolStaging.RegState
  reqs : List StagedTransfer
  deriving Repr, DecidableEq

/-- Events of `StagingMulti`. -/
inductive StagingMultiEv where
  | beginArm (callId uuid : Nat) (blocks : List Nat)
  | acquireArmLease (callId : Nat)
  | finishArm (callId : Nat)
  | reqStep (idx : Nat) (e : Pipeline.Ev)
  | retireRecv (idx : Nat)
  | recycleSrc (idx : Nat)
  | recycleAll (idx : Nat)
  deriving Repr, DecidableEq

namespace StagingMulti

def init (ranks peerCounts : List Nat) (numSlots : Nat) : StagingMultiState :=
  { ranks := ranks
    peerCounts := peerCounts
    reg := RegState.init numSlots
    reqs := [] }

/-- Pipeline events whose C++ path resolves a receiver `PoolStagingLease`
(`CopyPoolBlocks` / `GetBlockChunks` during push landing, `OnPoolReceived`,
H2D launch via `H2dPoolBlocks`, and H2D completion). -/
def isRecvStagingAccess : Pipeline.Ev → Bool
  | .landStream _ => true
  | .recv (.onPoolReceived _) => true
  | .recv (.h2dIssue _ true) => true
  | .recv (.h2dDone _ true) => true
  | _ => false

/-- Whether every destination block of `t` currently resolves to a live staging
slot for `t.uuid`. -/
def liveLeaseHeld (reg : PoolStaging.RegState) (t : StagedTransfer) : Bool :=
  t.blocks.all (fun b => (reg.arena.resolveBlockSlot t.uuid b).isSome)

/-- Corrupt every transfer's four buffers with `.junk` on write-after-release
or unleased receiver staging access. -/
def corruptAll (rs : List StagedTransfer) : List StagedTransfer :=
  rs.map fun x => { x with pipe := Pipeline.corruptBuffers x.pipe }

def step (policy : PoolStaging.RegistrationPolicy)
    (st : StagingMultiState) : StagingMultiEv → Option StagingMultiState
  | .beginArm callId uuid blocks =>
    (RegState.step policy st.reg (.beginArm callId uuid blocks)).map fun r' =>
      { st with reg := r' }
  | .acquireArmLease callId =>
    (RegState.step policy st.reg (.acquireArmLease callId)).map fun r' =>
      { st with reg := r' }
  | .finishArm callId =>
    match st.reg.findArm callId with
    | none => none
    | some arm =>
      (RegState.step policy st.reg (.finishArm callId)).bind fun reg' =>
        if !st.reg.hasActiveUuid arm.uuid then
          (Pipeline.step (Pipeline.initUnarmed st.ranks st.peerCounts) .armRecv).map fun p' =>
            { st with
              reg := reg'
              reqs := st.reqs ++ [{ uuid := arm.uuid, blocks := arm.blocks, pipe := p', recvRetired := false }] }
        else
          some { st with reg := reg' }
  | .reqStep idx e =>
    match e with
    | .armRecv => none
    | e =>
      match st.reqs[idx]? with
      | none => none
      | some t =>
        (Pipeline.step t.pipe e).map fun p' =>
          let reqs' := st.reqs.set idx { t with pipe := p' }
          let wroteRel := !Pipeline.isRecycleEv e && Pipeline.wroteReleased t.pipe p'
          let unleased := isRecvStagingAccess e && !liveLeaseHeld st.reg t
          if wroteRel || unleased then
            { st with reqs := corruptAll reqs' }
          else
            { st with reqs := reqs' }
  | .retireRecv idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if t.recvRetired = false && t.pipe.recv.life.hasStaging = false then
        (RegState.step policy st.reg (.settleSession t.uuid)).map fun reg' =>
          { st with
            reg := reg'
            reqs := st.reqs.set idx { t with recvRetired := true } }
      else
        none
  | .recycleSrc idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if Pipeline.SrcReleased t.pipe then
        some { st with reqs := st.reqs.set idx { t with pipe := Pipeline.recycleSrcBufs t.pipe } }
      else
        none
  | .recycleAll idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if Pipeline.HandedOff t.pipe && t.recvRetired then
        some { st with reqs := st.reqs.set idx { t with pipe := Pipeline.recycleAllBufs t.pipe } }
      else
        none

def sys (ranks peerCounts : List Nat) (numSlots : Nat) :
    System StagingMultiState StagingMultiEv :=
  ⟨init ranks peerCounts numSlots, step .reserveBeforeLease⟩

def sysLeaseBeforeReserve (ranks peerCounts : List Nat) (numSlots : Nat) :
    System StagingMultiState StagingMultiEv :=
  ⟨init ranks peerCounts numSlots, step .leaseBeforeReserve⟩

end StagingMulti

/-! ## Staging-access soundness helper -/

private theorem hasStaging_of_inFlight_pos {r : Recv} (hr : Recv.Inv r)
    (hpos : 0 < r.life.inFlight) : r.life.hasStaging = true := by
  have hnd : r.life.done = false := by
    cases hd : r.life.done
    · rfl
    · have hz := hr.life.done_idle hd; omega
  rw [hr.life.staging, hnd]; rfl

private theorem poolOps_pos_of_getElem?_holdsOp :
    ∀ {ps : List Pool} {idx : Nat} {pool : Pool},
      ps[idx]? = some pool → pool.stage.holdsOp = true → 0 < Recv.poolOps ps
  | [], _, _, h, _ => by cases h
  | p :: ps, 0, pool, h, hh => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h; subst h
    simp only [Recv.poolOps, hh, ↓reduceIte]; omega
  | p :: ps, n + 1, pool, h, hh => by
    simp only [List.getElem?_cons_succ] at h
    have ih := poolOps_pos_of_getElem?_holdsOp h hh
    simp only [Recv.poolOps]; split <;> omega

theorem isRecvStagingAccess_hasStaging {p p' : Pipeline} {e : Pipeline.Ev}
    (h : Pipeline.Inv p) (hs : Pipeline.step p e = some p')
    (hacc : StagingMulti.isRecvStagingAccess e = true) :
    p.recv.life.hasStaging = true := by
  cases e with
  | landStream _ =>
    dsimp only [Pipeline.step, Pipeline.landStream] at hs
    split at hs
    · rename_i hpushes
      have hpos : 0 < p.recv.life.inFlight := by
        have hacc' := h.recvInv.accounted; dsimp only [Recv.Accounted] at hacc'; omega
      exact hasStaging_of_inFlight_pos h.recvInv hpos
    · cases hs
  | recv er =>
    cases er with
    | onPoolReceived idx =>
      dsimp only [Pipeline.step] at hs
      have hr := (recvStep_fields hs).2
      dsimp only [Recv.step, Recv.onPoolReceived] at hr
      cases hg : p.recv.pools[idx]? with
      | none => simp only [hg] at hr; cases hr
      | some _ =>
        simp only [hg] at hr
        split at hr; · cases hr
        rename_i hcond
        have hnd : p.recv.life.done = false := by
          cases hd : p.recv.life.done
          · rfl
          · exact absurd (Or.inl hd) hcond
        rw [h.recvInv.life.staging, hnd]; rfl
    | h2dIssue idx ok =>
      cases ok
      · simp [StagingMulti.isRecvStagingAccess] at hacc
      · dsimp only [Pipeline.step] at hs
        have hr := (recvStep_fields hs).2
        dsimp only [Recv.step, Recv.h2dIssue] at hr
        cases hg : p.recv.pools[idx]? with
        | none => simp only [hg] at hr; cases hr
        | some pool =>
          simp only [hg] at hr
          split at hr; · cases hr
          rename_i hst
          have hqueued : pool.stage = .queued := by
            simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hst; exact hst
          have hpo := poolOps_pos_of_getElem?_holdsOp hg (by simp [hqueued, PoolStage.holdsOp])
          have hpos : 0 < p.recv.life.inFlight := by
            have hacc' := h.recvInv.accounted; dsimp only [Recv.Accounted] at hacc'; omega
          exact hasStaging_of_inFlight_pos h.recvInv hpos
    | h2dDone idx ok =>
      cases ok
      · simp [StagingMulti.isRecvStagingAccess] at hacc
      · dsimp only [Pipeline.step] at hs
        have hr := (recvStep_fields hs).2
        dsimp only [Recv.step, Recv.h2dDone] at hr
        cases hg : p.recv.pools[idx]? with
        | none => simp only [hg] at hr; cases hr
        | some pool =>
          simp only [hg] at hr
          split at hr; · cases hr
          rename_i hst
          have hready : pool.stage = .ready := by
            simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hst; exact hst
          have hpo := poolOps_pos_of_getElem?_holdsOp hg (by simp [hready, PoolStage.holdsOp])
          have hpos : 0 < p.recv.life.inFlight := by
            have hacc' := h.recvInv.accounted; dsimp only [Recv.Accounted] at hacc'; omega
          exact hasStaging_of_inFlight_pos h.recvInv hpos
    | pushBegin | pushEnd _ | h2dReady _ | cancel | publish =>
      simp [StagingMulti.isRecvStagingAccess] at hacc
  | armRecv | send _ | reclaim | reseatSrcStaging | reseatDstStaging =>
    simp [StagingMulti.isRecvStagingAccess] at hacc

/-! ## Inductive invariant for `StagingMulti.sys` (`.reserveBeforeLease`) -/

structure StagingMultiInv (ranks peerCounts : List Nat) (numSlots : Nat)
    (st : StagingMultiState) : Prop where
  ranks_eq : st.ranks = ranks
  peers_eq : st.peerCounts = peerCounts
  valid : Pipeline.validConfig ranks peerCounts = true
  numSlots_eq : st.reg.arena.numSlots = numSlots
  arenaInv : PoolStaging.ArenaInv st.reg.arena
  regInv : PoolStaging.ReserveBeforeLeaseInv st.reg
  reqs_inv : ∀ t ∈ st.reqs,
    Pipeline.Inv t.pipe ∧ t.pipe.numPools = ranks.length ∧ t.pipe.armed = true
  retired_no_staging : ∀ t ∈ st.reqs,
    t.recvRetired = true → t.pipe.recv.life.hasStaging = false
  unretired_active : ∀ t ∈ st.reqs,
    t.recvRetired = false → (t.uuid, t.blocks) ∈ st.reg.activeSessions
  unretired_nodup_uuid : ∀ (i j : Nat) (t₁ t₂ : StagedTransfer),
    st.reqs[i]? = some t₁ → st.reqs[j]? = some t₂ →
    t₁.recvRetired = false → t₂.recvRetired = false →
    t₁.uuid = t₂.uuid → i = j

private theorem init_stagingMultiInv {ranks peerCounts : List Nat} {numSlots : Nat}
    (hvalid : Pipeline.validConfig ranks peerCounts = true) :
    StagingMultiInv ranks peerCounts numSlots (StagingMulti.init ranks peerCounts numSlots) where
  ranks_eq := rfl
  peers_eq := rfl
  valid := hvalid
  numSlots_eq := rfl
  arenaInv := PoolStaging.init_inv numSlots
  regInv := PoolStaging.init_reserveBeforeLease_inv numSlots
  reqs_inv := fun _ h => by cases h
  retired_no_staging := fun _ h => by cases h
  unretired_active := fun _ h => by cases h
  unretired_nodup_uuid := fun _ _ _ _ h => by cases h

private theorem regState_activeSessions_mono_nonSettle
    {policy : RegistrationPolicy} {s s' : RegState} {e : RegEv}
    (hnot : match e with | .settleSession _ => False | _ => True)
    (hs : RegState.step policy s e = some s') :
    ∀ p ∈ s.activeSessions, p ∈ s'.activeSessions := by
  cases e with
  | settleSession _ => exact hnot.elim
  | beginArm _ _ _ =>
    dsimp only [RegState.step] at hs
    repeat' (split at hs; · cases hs)
    injection hs with hs'; subst hs'; intro p hp; exact hp
  | acquireArmLease callId =>
    dsimp only [RegState.step] at hs
    cases hf : s.findArm callId with
    | none => simp only [hf] at hs; cases hs
    | some arm =>
      simp only [hf] at hs
      split at hs; · cases hs
      cases hacq : s.arena.acquireLease arm.uuid arm.blocks with
      | none => simp only [hacq, Option.some.injEq] at hs; subst hs; intro p hp; exact hp
      | some _ => simp only [hacq, Option.some.injEq] at hs; subst hs; intro p hp; exact hp
  | finishArm callId =>
    dsimp only [RegState.step] at hs
    cases hf : s.findArm callId with
    | none => simp only [hf] at hs; cases hs
    | some arm =>
      simp only [hf] at hs
      split at hs; · cases hs
      split at hs
      · injection hs with hs'; subst hs'; intro p hp; exact hp
      · injection hs with hs'; subst hs'; intro p hp; exact List.mem_append_left _ hp

private theorem unleased_false_of_inv {ranks peerCounts : List Nat} {numSlots idx : Nat}
    {st : StagingMultiState} {t : StagedTransfer} {p' : Pipeline} {e : Pipeline.Ev}
    (h : StagingMultiInv ranks peerCounts numSlots st)
    (hget : st.reqs[idx]? = some t)
    (hp' : Pipeline.step t.pipe e = some p') :
    (StagingMulti.isRecvStagingAccess e && !StagingMulti.liveLeaseHeld st.reg t) = false := by
  have ⟨hpinv, _, _⟩ := h.reqs_inv t (getElem?_mem hget)
  cases hacc : StagingMulti.isRecvStagingAccess e
  · rfl
  · have hhstg := isRecvStagingAccess_hasStaging hpinv hp' hacc
    have hnr : t.recvRetired = false := by
      cases hret : t.recvRetired
      · rfl
      · have hf := h.retired_no_staging t (getElem?_mem hget) hret
        rw [hf] at hhstg; cases hhstg
    have hact := h.unretired_active t (getElem?_mem hget) hnr
    have hheld : StagingMulti.liveLeaseHeld st.reg t = true := by
      unfold StagingMulti.liveLeaseHeld
      rw [List.all_eq_true]
      intro b hb
      exact h.regInv.activeValid (t.uuid, t.blocks) hact b hb
    simp [hheld]

private theorem reqStep_eq_some_set {ranks peerCounts : List Nat} {numSlots idx : Nat}
    {st st' : StagingMultiState} {e : Pipeline.Ev}
    (h : StagingMultiInv ranks peerCounts numSlots st)
    (hs : StagingMulti.step .reserveBeforeLease st (.reqStep idx e) = some st') :
    ∃ t p', st.reqs[idx]? = some t ∧ Pipeline.step t.pipe e = some p' ∧
      e ≠ .armRecv ∧ st' = { st with reqs := st.reqs.set idx { t with pipe := p' } } := by
  cases e with
  | armRecv => cases hs
  | send _ | recv _ | landStream _ | reclaim | reseatSrcStaging | reseatDstStaging =>
    dsimp only [StagingMulti.step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp only [hget] at hs; cases hs
    | some t =>
      simp only [hget] at hs
      obtain ⟨p', hp', hs'⟩ := Option.map_eq_some_iff.mp hs
      have ⟨hpinv, _, _⟩ := h.reqs_inv t (getElem?_mem hget)
      have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hp'
      have hunl := unleased_false_of_inv h hget hp'
      simp only [hwf, hunl, Bool.false_or, Bool.false_eq_true, ↓reduceIte] at hs'
      exact ⟨t, p', rfl, hp', (by intro hc; cases hc), hs'.symm⟩

private theorem unretired_nodup_uuid_set_pipe {ranks peerCounts : List Nat} {numSlots idx : Nat}
    {st : StagingMultiState} {t : StagedTransfer} {p' : Pipeline}
    (h : StagingMultiInv ranks peerCounts numSlots st)
    (hget : st.reqs[idx]? = some t) :
    ∀ (i j : Nat) (t₁ t₂ : StagedTransfer),
      (st.reqs.set idx { t with pipe := p' })[i]? = some t₁ →
      (st.reqs.set idx { t with pipe := p' })[j]? = some t₂ →
      t₁.recvRetired = false → t₂.recvRetired = false →
      t₁.uuid = t₂.uuid → i = j := by
  intro i j t₁ t₂ h1 h2 hnr1 hnr2 hu
  have hl : ∀ {k : Nat} {x : StagedTransfer},
      (st.reqs.set idx { t with pipe := p' })[k]? = some x →
      x.recvRetired = false →
      ∃ x0 : StagedTransfer, st.reqs[k]? = some x0 ∧ x0.recvRetired = false ∧ x0.uuid = x.uuid := by
    intro k x hk hnrx
    by_cases hki : k = idx
    · subst hki
      rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hk
      subst hk; exact ⟨t, hget, hnrx, rfl⟩
    · rw [List.getElem?_set_ne (Ne.symm hki)] at hk
      exact ⟨x, hk, hnrx, rfl⟩
  obtain ⟨x₁, hx₁, hn₁, hu₁⟩ := hl h1 hnr1
  obtain ⟨x₂, hx₂, hn₂, hu₂⟩ := hl h2 hnr2
  exact h.unretired_nodup_uuid i j x₁ x₂ hx₁ hx₂ hn₁ hn₂ (by rw [hu₁, hu₂, hu])

private theorem step_stagingMultiInv {ranks peerCounts : List Nat} {numSlots : Nat}
    {st st' : StagingMultiState} {ev : StagingMultiEv}
    (h : StagingMultiInv ranks peerCounts numSlots st)
    (hs : StagingMulti.step .reserveBeforeLease st ev = some st') :
    StagingMultiInv ranks peerCounts numSlots st' := by
  cases ev with
  | beginArm _ _ _ | acquireArmLease _ =>
    dsimp only [StagingMulti.step] at hs
    obtain ⟨reg', hreg, rfl⟩ := Option.map_eq_some_iff.mp hs
    have ⟨ha', hns'⟩ := regState_step_arenaInv h.arenaInv hreg
    exact ⟨h.ranks_eq, h.peers_eq, h.valid, hns'.trans h.numSlots_eq, ha',
      step_reserveBeforeLease_inv h.regInv hreg, h.reqs_inv, h.retired_no_staging,
      fun t ht hnr => regState_activeSessions_mono_nonSettle trivial hreg _ (h.unretired_active t ht hnr),
      h.unretired_nodup_uuid⟩
  | finishArm callId =>
    dsimp only [StagingMulti.step] at hs
    cases hf : st.reg.findArm callId with
    | none => rw [hf] at hs; cases hs
    | some arm =>
      rw [hf] at hs
      obtain ⟨reg', hreg, hs'⟩ := Option.bind_eq_some_iff.mp hs
      have ⟨ha', hns'⟩ := regState_step_arenaInv h.arenaInv hreg
      have hregInv' := step_reserveBeforeLease_inv h.regInv hreg
      have hmono := regState_activeSessions_mono_nonSettle trivial hreg
      by_cases hact : st.reg.hasActiveUuid arm.uuid = true
      · simp only [hact, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          Option.some.injEq] at hs'
        subst hs'
        exact ⟨h.ranks_eq, h.peers_eq, h.valid, hns'.trans h.numSlots_eq, ha', hregInv',
          h.reqs_inv, h.retired_no_staging,
          fun t ht hnr => hmono _ (h.unretired_active t ht hnr), h.unretired_nodup_uuid⟩
      · have hact_f : st.reg.hasActiveUuid arm.uuid = false := by
          cases hb : st.reg.hasActiveUuid arm.uuid <;> simp_all
        simp only [hact_f, Bool.not_false, ↓reduceIte] at hs'
        obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
        subst hs''
        have hp_eq : p' = Pipeline.init ranks peerCounts := by
          rw [h.ranks_eq, h.peers_eq] at hp'
          simp [Pipeline.step, Pipeline.armRecv, Pipeline.initUnarmed, Pipeline.init] at hp'
          exact hp'.symm
        have hreg_act_new : (arm.uuid, arm.blocks) ∈ reg'.activeSessions := by
          dsimp only [RegState.step] at hreg
          simp only [hf] at hreg
          split at hreg; · cases hreg
          simp only [Option.some.injEq] at hreg
          subst hreg
          exact List.mem_append_right _ List.mem_cons_self
        have hno_old_uuid : ∀ t ∈ st.reqs, t.recvRetired = false → t.uuid ≠ arm.uuid := by
          intro t ht hnr heq
          have hm := h.unretired_active t ht hnr
          have hany : st.reg.hasActiveUuid arm.uuid = true :=
            List.any_eq_true.mpr ⟨(t.uuid, t.blocks), hm, beq_iff_eq.mpr heq⟩
          rw [hact_f] at hany; cases hany
        refine ⟨h.ranks_eq, h.peers_eq, h.valid, hns'.trans h.numSlots_eq, ha', hregInv',
          ?_, ?_, ?_, ?_⟩
        · intro t ht
          rcases List.mem_append.mp ht with ht | ht
          · exact h.reqs_inv t ht
          · simp only [List.mem_singleton] at ht; subst ht
            rw [hp_eq]
            exact ⟨Pipeline.inv_init h.valid, rfl, rfl⟩
        · intro t ht hret
          rcases List.mem_append.mp ht with ht | ht
          · exact h.retired_no_staging t ht hret
          · simp only [List.mem_singleton] at ht; subst ht; cases hret
        · intro t ht hnr
          rcases List.mem_append.mp ht with ht | ht
          · exact hmono _ (h.unretired_active t ht hnr)
          · simp only [List.mem_singleton] at ht; subst ht; exact hreg_act_new
        · intro i j t₁ t₂ h1 h2 hnr1 hnr2 hu
          by_cases hi : i < st.reqs.length <;> by_cases hj : j < st.reqs.length
          · rw [List.getElem?_append_left hi] at h1
            rw [List.getElem?_append_left hj] at h2
            exact h.unretired_nodup_uuid i j t₁ t₂ h1 h2 hnr1 hnr2 hu
          · rw [List.getElem?_append_left hi] at h1
            rw [List.getElem?_append_right (Nat.le_of_not_lt hj)] at h2
            have ht2 : t₂ = { uuid := arm.uuid, blocks := arm.blocks, pipe := p', recvRetired := false } := by
              cases hsub : j - st.reqs.length with
              | zero => rw [hsub] at h2; simpa using h2.symm
              | succ _ => rw [hsub] at h2; cases h2
            subst ht2
            exact absurd hu (hno_old_uuid t₁ (getElem?_mem h1) hnr1)
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h1
            rw [List.getElem?_append_left hj] at h2
            have ht1 : t₁ = { uuid := arm.uuid, blocks := arm.blocks, pipe := p', recvRetired := false } := by
              cases hsub : i - st.reqs.length with
              | zero => rw [hsub] at h1; simpa using h1.symm
              | succ _ => rw [hsub] at h1; cases h1
            subst ht1
            exact absurd hu.symm (hno_old_uuid t₂ (getElem?_mem h2) hnr2)
          · have hi0 : i - st.reqs.length = 0 := by
              rw [List.getElem?_append_right (Nat.le_of_not_lt hi)] at h1
              cases hsub : i - st.reqs.length with
              | zero => rfl
              | succ _ => rw [hsub] at h1; cases h1
            have hj0 : j - st.reqs.length = 0 := by
              rw [List.getElem?_append_right (Nat.le_of_not_lt hj)] at h2
              cases hsub : j - st.reqs.length with
              | zero => rfl
              | succ _ => rw [hsub] at h2; cases h2
            omega
  | reqStep idx e =>
    obtain ⟨t, p', hget, hp', _, hs'⟩ := reqStep_eq_some_set h hs
    subst hs'
    have ⟨hpinv, hpn, hpa⟩ := h.reqs_inv t (getElem?_mem hget)
    have hpa' := (pipeline_step_armed_true hpa hp').2
    refine ⟨h.ranks_eq, h.peers_eq, h.valid, h.numSlots_eq, h.arenaInv, h.regInv,
      ?_, ?_, ?_, ?_⟩
    · intro x hx
      rcases mem_set_cases hx with rfl | hx
      · exact ⟨Pipeline.step_inv hpinv hp', (Pipeline.step_numPools hp').trans hpn, hpa'⟩
      · exact h.reqs_inv x hx
    · intro x hx hret
      rcases mem_set_cases hx with rfl | hx
      · exact pipeline_step_recv_hasStaging_false hpinv
          (h.retired_no_staging t (getElem?_mem hget) hret) hp'
      · exact h.retired_no_staging x hx hret
    · intro x hx hnr
      rcases mem_set_cases hx with rfl | hx
      · exact h.unretired_active t (getElem?_mem hget) hnr
      · exact h.unretired_active x hx hnr
    · exact unretired_nodup_uuid_set_pipe h hget
  | retireRecv idx =>
    dsimp only [StagingMulti.step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp only [hget] at hs; cases hs
    | some t =>
      simp only [hget] at hs
      split at hs
      · rename_i hcond
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        obtain ⟨hreg', hreg, hs'⟩ := Option.map_eq_some_iff.mp hs
        subst hs'
        have ⟨ha', hns'⟩ := regState_step_arenaInv h.arenaInv hreg
        have hregInv' := step_reserveBeforeLease_inv h.regInv hreg
        have hcond_ret : t.recvRetired = false := hcond.1
        have hcond_stg : t.pipe.recv.life.hasStaging = false := hcond.2
        refine ⟨h.ranks_eq, h.peers_eq, h.valid, hns'.trans h.numSlots_eq, ha', hregInv',
          ?_, ?_, ?_, ?_⟩
        · intro x hx
          rcases mem_set_cases hx with rfl | hx
          · exact h.reqs_inv t (getElem?_mem hget)
          · exact h.reqs_inv x hx
        · intro x hx hret
          rcases mem_set_cases hx with rfl | hx
          · exact hcond_stg
          · exact h.retired_no_staging x hx hret
        · intro x hx hnr
          obtain ⟨j, hget_j⟩ := List.mem_iff_getElem?.mp hx
          by_cases hji : j = idx
          · subst hji
            rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hget_j
            subst hget_j; cases hnr
          · rw [List.getElem?_set_ne (Ne.symm hji)] at hget_j
            have hne_uuid : x.uuid ≠ t.uuid := fun heq =>
              hji (h.unretired_nodup_uuid j idx x t hget_j hget hnr hcond_ret heq)
            have hact_old := h.unretired_active x (getElem?_mem hget_j) hnr
            dsimp only [RegState.step] at hreg
            split at hreg; · cases hreg
            injection hreg with hr'; subst hr'
            exact List.mem_filter.mpr ⟨hact_old, bne_iff_ne.mpr hne_uuid⟩
        · intro i j t₁ t₂ h1 h2 hnr1 hnr2 hu
          have hl : ∀ {k : Nat} {x : StagedTransfer},
              (st.reqs.set idx { t with recvRetired := true })[k]? = some x →
              x.recvRetired = false → st.reqs[k]? = some x := by
            intro k x hk hnrx
            by_cases hki : k = idx
            · subst hki
              rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hk
              subst hk; cases hnrx
            · rw [List.getElem?_set_ne (Ne.symm hki)] at hk; exact hk
          exact h.unretired_nodup_uuid i j t₁ t₂ (hl h1 hnr1) (hl h2 hnr2) hnr1 hnr2 hu
      · cases hs
  | recycleSrc idx =>
    dsimp only [StagingMulti.step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp only [hget] at hs; cases hs
    | some t =>
      simp only [hget] at hs
      split at hs
      · rename_i hrel
        injection hs with hs'; subst hs'
        have ⟨hpinv, hpn, hpa⟩ := h.reqs_inv t (getElem?_mem hget)
        refine ⟨h.ranks_eq, h.peers_eq, h.valid, h.numSlots_eq, h.arenaInv, h.regInv,
          ?_, ?_, ?_, unretired_nodup_uuid_set_pipe h hget⟩
        · intro x hx
          rcases mem_set_cases hx with rfl | hx
          · exact ⟨hpinv.recycleSrcBufs hrel, hpn, hpa⟩
          · exact h.reqs_inv x hx
        · intro x hx hret
          rcases mem_set_cases hx with rfl | hx
          · exact h.retired_no_staging t (getElem?_mem hget) hret
          · exact h.retired_no_staging x hx hret
        · intro x hx hnr
          rcases mem_set_cases hx with rfl | hx
          · exact h.unretired_active t (getElem?_mem hget) hnr
          · exact h.unretired_active x hx hnr
      · cases hs
  | recycleAll idx =>
    dsimp only [StagingMulti.step] at hs
    cases hget : st.reqs[idx]? with
    | none => simp only [hget] at hs; cases hs
    | some t =>
      simp only [hget] at hs
      split at hs
      · rename_i hcond
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        injection hs with hs'; subst hs'
        have ⟨hpinv, hpn, hpa⟩ := h.reqs_inv t (getElem?_mem hget)
        refine ⟨h.ranks_eq, h.peers_eq, h.valid, h.numSlots_eq, h.arenaInv, h.regInv,
          ?_, ?_, ?_, unretired_nodup_uuid_set_pipe h hget⟩
        · intro x hx
          rcases mem_set_cases hx with rfl | hx
          · exact ⟨hpinv.recycleAllBufs (by simpa using hcond.1), hpn, hpa⟩
          · exact h.reqs_inv x hx
        · intro x hx hret
          rcases mem_set_cases hx with rfl | hx
          · exact h.retired_no_staging t (getElem?_mem hget) hret
          · exact h.retired_no_staging x hx hret
        · intro x hx hnr
          rcases mem_set_cases hx with rfl | hx
          · exact h.unretired_active t (getElem?_mem hget) hnr
          · exact h.unretired_active x hx hnr
      · cases hs

theorem reachable_stagingMultiInv {ranks peerCounts : List Nat} {numSlots : Nat}
    {st : StagingMultiState}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st) :
    StagingMultiInv ranks peerCounts numSlots st :=
  (StagingMulti.sys ranks peerCounts numSlots).reachable_induction
    (init_stagingMultiInv hvalid) (fun _ _ _ hi hs => step_stagingMultiInv hi hs) hr

/-! ## Headline theorems -/

/-- **Bounded arena slot conservation:** across all registrations, failures,
concurrent transfers, and retirements, `totalSlots = numSlots` and no slot is
duplicated between `freeSlots` and active leases. -/
theorem stagingMulti_slot_conservation {ranks peerCounts : List Nat} {numSlots : Nat}
    {st : StagingMultiState}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st) :
    st.reg.arena.totalSlots = numSlots ∧ st.reg.arena.allSlots.Nodup := by
  have hinv := reachable_stagingMultiInv hvalid hr
  exact ⟨hinv.arenaInv.conservation.trans hinv.numSlots_eq, hinv.arenaInv.nodupSlots⟩

/-- **Live transfers hold valid leases:** every transfer whose receiver still
holds a staging lease is unretired, active in `sessions_`, and resolves every
destination block to an allocated arena slot. -/
theorem stagingMulti_live_transfers_hold_leases {ranks peerCounts : List Nat} {numSlots : Nat}
    {st : StagingMultiState} {idx : Nat} {t : StagedTransfer}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hhstg : t.pipe.recv.life.hasStaging = true) :
    t.recvRetired = false ∧
    (t.uuid, t.blocks) ∈ st.reg.activeSessions ∧
    (∀ b ∈ t.blocks, (st.reg.arena.resolveBlockSlot t.uuid b).isSome = true) := by
  have hinv := reachable_stagingMultiInv hvalid hr
  have hnr : t.recvRetired = false := by
    cases hret : t.recvRetired
    · rfl
    · have hf := hinv.retired_no_staging t (getElem?_mem hget) hret
      rw [hf] at hhstg; cases hhstg
  have hact := hinv.unretired_active t (getElem?_mem hget) hnr
  exact ⟨hnr, hact, fun b hb => hinv.regInv.activeValid (t.uuid, t.blocks) hact b hb⟩

/-- **Cross-transfer staging slot disjointness:** distinct transfers whose
receivers hold live staging leases have distinct UUIDs and never resolve any
block IDs (even identical device block IDs) to the same `PoolStagingStorage`
slot. -/
theorem stagingMulti_no_slot_aliasing {ranks peerCounts : List Nat} {numSlots : Nat}
    {st : StagingMultiState} {idx₁ idx₂ b₁ b₂ s₁ s₂ : Nat} {t₁ t₂ : StagedTransfer}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st)
    (hne : idx₁ ≠ idx₂)
    (h1 : st.reqs[idx₁]? = some t₁) (h2 : st.reqs[idx₂]? = some t₂)
    (hs1 : t₁.pipe.recv.life.hasStaging = true) (hs2 : t₂.pipe.recv.life.hasStaging = true)
    (hr1 : st.reg.arena.resolveBlockSlot t₁.uuid b₁ = some s₁)
    (hr2 : st.reg.arena.resolveBlockSlot t₂.uuid b₂ = some s₂) :
    t₁.uuid ≠ t₂.uuid ∧ s₁ ≠ s₂ := by
  have hinv := reachable_stagingMultiInv hvalid hr
  have hnr1 := (stagingMulti_live_transfers_hold_leases hvalid hr h1 hs1).1
  have hnr2 := (stagingMulti_live_transfers_hold_leases hvalid hr h2 hs2).1
  have hu_ne : t₁.uuid ≠ t₂.uuid := fun heq =>
    hne (hinv.unretired_nodup_uuid idx₁ idx₂ t₁ t₂ h1 h2 hnr1 hnr2 heq)
  exact ⟨hu_ne, no_slot_aliasing_between_distinct_uuids hinv.arenaInv hu_ne hr1 hr2⟩

/-- **Publication data correctness under bounded staging:** whenever any
transfer publishes `done_recving = some true`, its `dstHbm` holds
`Pipeline.good ranks.length`. -/
theorem stagingMulti_data_correct {ranks peerCounts : List Nat} {numSlots : Nat}
    {st : StagingMultiState} {idx : Nat} {t : StagedTransfer}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hp : t.pipe.recv.published = some true) :
    t.pipe.dstHbm = Pipeline.good ranks.length := by
  have hinv := reachable_stagingMultiInv hvalid hr
  have ⟨hpinv, hpn, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
  rw [← hpn]
  exact (Pipeline.inv_safe hpinv).1 hp

private theorem step_dstHbm_quiet {ranks peerCounts : List Nat} {numSlots : Nat}
    {st st' : StagingMultiState} {idx : Nat} {t : StagedTransfer} {ev : StagingMultiEv}
    (hinv : StagingMultiInv ranks peerCounts numSlots st)
    (hget : st.reqs[idx]? = some t) (hp : t.pipe.recv.published ≠ none)
    (hs : StagingMulti.step .reserveBeforeLease st ev = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.pipe.dstHbm = t.pipe.dstHbm ∧
      t'.pipe.recv.published ≠ none := by
  have hlt : idx < st.reqs.length := lt_length_of_getElem?_eq hget
  cases ev with
  | beginArm _ _ _ | acquireArmLease _ =>
    dsimp only [StagingMulti.step] at hs
    obtain ⟨_, _, hs'⟩ := Option.map_eq_some_iff.mp hs
    subst hs'
    exact ⟨t, hget, rfl, hp⟩
  | finishArm callId =>
    dsimp only [StagingMulti.step] at hs
    cases hf : st.reg.findArm callId with
    | none => simp only [hf] at hs; cases hs
    | some arm =>
      simp only [hf] at hs
      obtain ⟨_, _, hs'⟩ := Option.bind_eq_some_iff.mp hs
      split at hs'
      · obtain ⟨_, _, hs''⟩ := Option.map_eq_some_iff.mp hs'
        subst hs''
        exact ⟨t, by simpa [List.getElem?_append_left hlt] using hget, rfl, hp⟩
      · injection hs' with hs''; subst hs''
        exact ⟨t, hget, rfl, hp⟩
  | reqStep j e =>
    obtain ⟨tj, pj', hg, hpj', _, hs'⟩ := reqStep_eq_some_set hinv hs
    subst hs'
    have ⟨hpj_inv, _, _⟩ := hinv.reqs_inv tj (getElem?_mem hg)
    by_cases hji : j = idx
    · subst hji
      rw [hget, Option.some.injEq] at hg; subst hg
      have hq := Pipeline.dstHbm_quiet hpj_inv hp hpj'
      exact ⟨{ t with pipe := pj' }, List.getElem?_set_self hlt, hq.1, hq.2.1 ▸ hp⟩
    · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, hp⟩
  | retireRecv j =>
    dsimp only [StagingMulti.step] at hs
    cases hg : st.reqs[j]? with
    | none => simp only [hg] at hs; cases hs
    | some tj =>
      simp only [hg] at hs
      split at hs
      · obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs
        by_cases hji : j = idx
        · subst hji
          rw [hget, Option.some.injEq] at hg; subst hg
          exact ⟨{ t with recvRetired := true }, List.getElem?_set_self hlt, rfl, hp⟩
        · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, hp⟩
      · cases hs
  | recycleSrc j | recycleAll j =>
    dsimp only [StagingMulti.step] at hs
    cases hg : st.reqs[j]? with
    | none => simp only [hg] at hs; cases hs
    | some tj =>
      simp only [hg] at hs
      split at hs
      · injection hs with hs'; subst hs'
        by_cases hji : j = idx
        · subst hji
          rw [hget, Option.some.injEq] at hg; subst hg
          exact ⟨_, List.getElem?_set_self hlt, rfl, hp⟩
        · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, hp⟩
      · cases hs

private theorem runFrom_dstHbm_quiet {ranks peerCounts : List Nat} {numSlots idx : Nat} :
    ∀ (evs : List StagingMultiEv) {st st' : StagingMultiState} {t : StagedTransfer},
      StagingMultiInv ranks peerCounts numSlots st →
      st.reqs[idx]? = some t → t.pipe.recv.published ≠ none →
      (StagingMulti.sys ranks peerCounts numSlots).runFrom st evs = some st' →
      ∃ t', st'.reqs[idx]? = some t' ∧ t'.pipe.dstHbm = t.pipe.dstHbm
  | [], _, _, t, _, hget, _, hr => by
    simp [System.runFrom] at hr; subst hr; exact ⟨t, hget, rfl⟩
  | ev :: evs, st, st', t, hinv, hget, hp, hr => by
    simp only [System.runFrom, StagingMulti.sys, List.foldlM_cons] at hr
    cases hse : StagingMulti.step .reserveBeforeLease st ev with
    | none => simp [hse] at hr
    | some st₁ =>
      simp only [hse] at hr
      obtain ⟨t₁, hget₁, hd₁, hp₁⟩ := step_dstHbm_quiet hinv hget hp hse
      obtain ⟨t', hget', hd'⟩ :=
        @runFrom_dstHbm_quiet ranks peerCounts numSlots idx evs _ _ t₁
          (step_stagingMultiInv hinv hse) hget₁ hp₁ hr
      exact ⟨t', hget', hd'.trans hd₁⟩

/-- **Post-publication HBM safety under bounded staging:** once any transfer
publishes `done_recving = some true`, its `dstHbm` remains
`Pipeline.good ranks.length` across all subsequent registrations, arena
acquisitions/retirements, concurrent transfers, and buffer recycling. -/
theorem stagingMulti_attention_safe {ranks peerCounts : List Nat} {numSlots : Nat}
    {st st' : StagingMultiState} {idx : Nat} {t : StagedTransfer}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hp : t.pipe.recv.published = some true)
    (evs : List StagingMultiEv)
    (hrun : (StagingMulti.sys ranks peerCounts numSlots).runFrom st evs = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.pipe.dstHbm = Pipeline.good ranks.length := by
  have hinv := reachable_stagingMultiInv hvalid hr
  obtain ⟨t', hget', hd⟩ := runFrom_dstHbm_quiet evs hinv hget (by simp [hp]) hrun
  exact ⟨t', hget', hd.trans (stagingMulti_data_correct hvalid hr hget hp)⟩

private theorem runFrom_pipeSteps {ranks peerCounts : List Nat} {numSlots idx : Nat} :
    ∀ (evs : List Pipeline.Ev) {st : StagingMultiState} {t : StagedTransfer} {p' : Pipeline},
      StagingMultiInv ranks peerCounts numSlots st →
      st.reqs[idx]? = some t →
      (Pipeline.sys ranks peerCounts).runFrom t.pipe evs = some p' →
      ∃ st', (StagingMulti.sys ranks peerCounts numSlots).runFrom st (evs.map (.reqStep idx)) = some st' ∧
        StagingMultiInv ranks peerCounts numSlots st' ∧
        st'.reqs[idx]? = some { t with pipe := p' }
  | [], st, t, p', hinv, hget, hr => by
    simp [System.runFrom] at hr; subst hr; exact ⟨st, rfl, hinv, hget⟩
  | e :: evs, st, t, p', hinv, hget, hr => by
    simp only [System.runFrom, Pipeline.sys, StagingMulti.sys, List.map_cons, List.foldlM_cons] at hr ⊢
    cases hse : Pipeline.step t.pipe e with
    | none => simp [hse] at hr
    | some p₁ =>
      simp only [hse] at hr
      have ⟨hpinv, _, hpa⟩ := hinv.reqs_inv t (getElem?_mem hget)
      have hne_arm := (pipeline_step_armed_true hpa hse).1
      have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hse
      have hunl := unleased_false_of_inv hinv hget hse
      have hstep_sm : StagingMulti.step .reserveBeforeLease st (.reqStep idx e) =
          some { st with reqs := st.reqs.set idx { t with pipe := p₁ } } := by
        cases e with
        | armRecv => exact absurd rfl hne_arm
        | send _ | recv _ | landStream _ | reclaim | reseatSrcStaging | reseatDstStaging =>
          simp only [StagingMulti.step, hget, hse, Option.map_some, hwf, hunl,
            Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      simp only [hstep_sm]
      have hinv₁ := step_stagingMultiInv hinv hstep_sm
      have hget₁ : ({ st with reqs := st.reqs.set idx { t with pipe := p₁ } } :
          StagingMultiState).reqs[idx]? = some { t with pipe := p₁ } :=
        List.getElem?_set_self (lt_length_of_getElem?_eq hget)
      exact @runFrom_pipeSteps ranks peerCounts numSlots idx evs _ { t with pipe := p₁ } p'
        hinv₁ hget₁ hr

/-- **Progress and lease release under bounded staging:** from any reachable
state and any transfer `idx`, a finite trace drains `idx` to `HandedOff`,
retires its receive lease back to `PoolStagingStorage`, and enables both
`.recycleSrc idx` and `.recycleAll idx`. -/
theorem stagingMulti_progress {ranks peerCounts : List Nat} {numSlots : Nat}
    {st : StagingMultiState} {idx : Nat} {t : StagedTransfer}
    (hvalid : Pipeline.validConfig ranks peerCounts = true)
    (hr : (StagingMulti.sys ranks peerCounts numSlots).Reachable st)
    (hget : st.reqs[idx]? = some t) :
    ∃ evs st' t',
      (StagingMulti.sys ranks peerCounts numSlots).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some t' ∧
      Pipeline.HandedOff t'.pipe ∧
      t'.recvRetired = true ∧
      (StagingMulti.step .reserveBeforeLease st' (.recycleSrc idx)).isSome = true ∧
      (StagingMulti.step .reserveBeforeLease st' (.recycleAll idx)).isSome = true := by
  have hinv := reachable_stagingMultiInv hvalid hr
  have ⟨hpinv, _, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
  obtain ⟨evs₁, p', hrun₁, hhand⟩ := Pipeline.inv_can_handoff hpinv
  obtain ⟨st₁, hsm₁, hinv₁, hget₁⟩ := runFrom_pipeSteps evs₁ hinv hget hrun₁
  cases hret : t.recvRetired
  · have hact : st₁.reg.hasActiveUuid t.uuid = true := by
      have hm := hinv₁.unretired_active
        { t with pipe := p' } (getElem?_mem hget₁) hret
      exact List.any_eq_true.mpr ⟨(t.uuid, t.blocks), hm, beq_self_eq_true t.uuid⟩
    let reg' : RegState :=
      { st₁.reg with
        arena := st₁.reg.arena.releaseLease t.uuid
        activeSessions := st₁.reg.activeSessions.filter (fun p => p.1 != t.uuid) }
    let t' : StagedTransfer := { t with pipe := p', recvRetired := true }
    let st₂ : StagingMultiState :=
      { st₁ with reg := reg', reqs := st₁.reqs.set idx t' }
    have hstep_ret : StagingMulti.step .reserveBeforeLease st₁ (.retireRecv idx) = some st₂ := by
      simp [StagingMulti.step, hget₁, hret, hhand.2.1, RegState.step, hact, reg', t', st₂]
    have hget₂ : st₂.reqs[idx]? = some t' :=
      List.getElem?_set_self (lt_length_of_getElem?_eq hget₁)
    refine ⟨evs₁.map (.reqStep idx) ++ [.retireRecv idx], st₂, t', ?_, hget₂, hhand, rfl, ?_, ?_⟩
    · exact (StagingMulti.sys ranks peerCounts numSlots).runFrom_append
        (evs₁.map (.reqStep idx)) [.retireRecv idx] hsm₁ (by simp [System.runFrom, StagingMulti.sys, hstep_ret])
    · simp [StagingMulti.step, hget₂, t', hhand.srcReleased]
    · simp [StagingMulti.step, hget₂, t', hhand]
  · refine ⟨evs₁.map (.reqStep idx), st₁, { t with pipe := p' }, hsm₁, hget₁, hhand, hret, ?_, ?_⟩
    · simp [StagingMulti.step, hget₁, hhand.srcReleased]
    · simp [StagingMulti.step, hget₁, hret, hhand]

end TpuSyncVerify.Transfer.Reshard.StagingMultiRequest

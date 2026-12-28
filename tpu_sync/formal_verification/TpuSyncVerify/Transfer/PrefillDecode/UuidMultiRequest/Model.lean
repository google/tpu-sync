import TpuSyncVerify.Transfer.PrefillDecode.MultiRequest
import TpuSyncVerify.Transfer.PrefillDecode.UuidTable

/-! # `UuidMultiRequest.Model`: synchronized product of `UuidTable` and `MultiRequest`

Part of `TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest`; the module
docstring and source map live in `UuidMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

open TpuSyncVerify
open TpuSyncVerify.Transfer.PrefillDecode

/-! ## Pipeline step projection helpers -/

private theorem pipe_sendStep_proj {p p' : Pipeline} {se : Send.Ev}
    (hs : Pipeline.sendStep p se = some p') :
    Send.step p.send se = some p'.send ∧ p'.recv = p.recv ∧ p'.registered = p.registered := by
  cases se with
  | d2hReady | h2hDone _ => simp [Pipeline.sendStep] at hs
  | beginPull =>
    dsimp only [Pipeline.sendStep] at hs
    split at hs
    · obtain ⟨_, hss, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨hss, rfl, rfl⟩
    · cases hs
  | wake _ =>
    dsimp only [Pipeline.sendStep] at hs
    split at hs
    · obtain ⟨_, hss, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨hss, rfl, rfl⟩
    · cases hs
  | start | d2hBegin | d2hIssue _ | d2hEnd | h2hIssue | sendNext | cancel | publish =>
    dsimp only [Pipeline.sendStep] at hs
    obtain ⟨_, hss, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨hss, rfl, rfl⟩

private theorem pipe_recvStep_proj {p p' : Pipeline} {re : Recv.Ev}
    (hs : Pipeline.recvStep p re = some p') :
    Recv.step p.recv re = some p'.recv ∧ p'.send = p.send ∧ p'.registered = p.registered := by
  cases re with
  | h2dBegin | h2dIssue _ | h2dReady => simp [Pipeline.recvStep] at hs
  | pullReply _ =>
    dsimp only [Pipeline.recvStep] at hs
    split at hs
    · obtain ⟨_, hrr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨hrr, rfl, rfl⟩
    · cases hs
  | pushBegin | pushEnd | h2dDone _ | netAccount | pollReady | cancel | publish =>
    dsimp only [Pipeline.recvStep] at hs
    obtain ⟨_, hrr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨hrr, rfl, rfl⟩

theorem pipe_step_send_recv_reg {p p' : Pipeline} {e : Pipeline.Ev}
    (hne : e ≠ .notifyForRead) (hs : Pipeline.step p e = some p') :
    p'.registered = p.registered ∧
    (match e with
      | .send se => Send.step p.send se = some p'.send ∧ p'.recv = p.recv
      | .d2hReady _ => Send.step p.send .d2hReady = some p'.send ∧ p'.recv = p.recv
      | .h2hDone _ ok => Send.step p.send (.h2hDone ok) = some p'.send ∧ p'.recv = p.recv
      | .recv re => Recv.step p.recv re = some p'.recv ∧ p'.send = p.send
      | .h2dBegin _ => Recv.step p.recv .h2dBegin = some p'.recv ∧ p'.send = p.send
      | .h2dIssue _ ok => Recv.step p.recv (.h2dIssue ok) = some p'.recv ∧ p'.send = p.send
      | .h2dReady _ => Recv.step p.recv .h2dReady = some p'.recv ∧ p'.send = p.send
      | _ => p'.send = p.send ∧ p'.recv = p.recv) := by
  cases e with
  | notifyForRead => exact absurd rfl hne
  | send se =>
    have ⟨h1, h2, h3⟩ := pipe_sendStep_proj hs; exact ⟨h3, h1, h2⟩
  | recv re =>
    have ⟨h1, h2, h3⟩ := pipe_recvStep_proj hs; exact ⟨h3, h1, h2⟩
  | d2hReady _ =>
    dsimp only [Pipeline.step, Pipeline.d2hReady] at hs
    split at hs
    · obtain ⟨_, hss, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hss, rfl⟩
    · cases hs
  | h2hDone _ ok =>
    dsimp only [Pipeline.step, Pipeline.h2hDone] at hs
    split at hs
    · obtain ⟨_, hss, hs'⟩ := Option.map_eq_some_iff.mp hs
      split at hs' <;> (subst hs'; exact ⟨rfl, hss, rfl⟩)
    · cases hs
  | h2dBegin _ =>
    dsimp only [Pipeline.step, Pipeline.h2dBegin] at hs
    split at hs
    · obtain ⟨_, hrr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hrr, rfl⟩
    · cases hs
  | h2dIssue _ ok =>
    dsimp only [Pipeline.step, Pipeline.h2dIssue] at hs
    split at hs
    · obtain ⟨_, hrr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hrr, rfl⟩
    · cases hs
  | h2dReady _ =>
    dsimp only [Pipeline.step, Pipeline.h2dReady] at hs
    split at hs
    · obtain ⟨_, hrr, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨rfl, hrr, rfl⟩
    · cases hs
  | land l =>
    dsimp only [Pipeline.step, Pipeline.land] at hs
    split at hs
    · cases hw : p.wire[l]? with
      | none => simp only [hw] at hs; cases hs
      | some _ =>
        simp only [hw] at hs
        split at hs
        · cases hs
        · injection hs with hs'; subst hs'; exact ⟨rfl, rfl, rfl⟩
    · cases hs
  | pullWait | reclaim | reseatPrefillStaging | reseatDecodeStaging =>
    simp only [Pipeline.step, Pipeline.pullWait, Pipeline.reclaim,
      Pipeline.reseatPrefillStaging, Pipeline.reseatDecodeStaging] at hs
    split at hs
    · injection hs with hs'; subst hs'; exact ⟨rfl, rfl, rfl⟩
    · cases hs

private theorem send_published_eq_of_send_step_ne_publish {s s' : Send} {se : Send.Ev}
    (hne : se ≠ .publish) (hs : Send.step s se = some s') :
    s'.published = s.published := by
  cases se <;> (try exact absurd rfl hne) <;>
    (simp only [Send.step, Send.beginPull, Send.start, Send.d2hBegin, Send.d2hIssue,
      Send.markD2hReady, Send.d2hEnd, Send.wake, Send.h2hIssue, Send.sendNext,
      Send.h2hDone, Send.cancel] at hs; (repeat' split at hs)) <;>
    first
      | (simp only [Option.map_eq_some_iff] at hs; obtain ⟨l, _, rfl⟩ := hs; rfl)
      | (cases hs <;> simp only [Send.endOp, Send.finish, Send.trySendNext,
          Transfer.Lifecycle.finishOnceLocked_inFlight] <;> (repeat' split) <;> rfl)

private theorem recv_published_eq_of_recv_step_ne_publish {s s' : Recv} {re : Recv.Ev}
    (hne : re ≠ .publish) (hs : Recv.step s re = some s') :
    s'.published = s.published := by
  cases re <;> (try exact absurd rfl hne) <;>
    (simp only [Recv.step, Recv.pushBegin, Recv.pushEnd, Recv.pullReply, Recv.h2dBegin,
      Recv.h2dIssue, Recv.h2dReady, Recv.h2dDone, Recv.netAccount, Recv.pollReady,
      Recv.cancel] at hs; (repeat' split at hs)) <;>
    first
      | (simp only [Option.map_eq_some_iff] at hs; obtain ⟨l, _, rfl⟩ := hs; rfl)
      | (cases hs <;> (repeat' split) <;> rfl)

theorem send_published_eq_of_step_ne_publish {p p' : Pipeline} {e : Pipeline.Ev}
    (hneN : e ≠ .notifyForRead) (hneP : e ≠ .send .publish)
    (hs : Pipeline.step p e = some p') :
    p'.send.published = p.send.published := by
  have ⟨_, hproj⟩ := pipe_step_send_recv_reg hneN hs
  cases e with
  | notifyForRead => exact absurd rfl hneN
  | send se => exact send_published_eq_of_send_step_ne_publish (fun hc => hneP (congrArg _ hc)) hproj.1
  | d2hReady _ => exact send_published_eq_of_send_step_ne_publish (by intro c; cases c) hproj.1
  | h2hDone _ _ => exact send_published_eq_of_send_step_ne_publish (by intro c; cases c) hproj.1
  | recv _ | h2dBegin _ | h2dIssue _ _ | h2dReady _ => rw [hproj.2]
  | pullWait | land _ | reclaim | reseatPrefillStaging | reseatDecodeStaging => rw [hproj.1]

theorem recv_published_eq_of_step_ne_publish {p p' : Pipeline} {e : Pipeline.Ev}
    (hneN : e ≠ .notifyForRead) (hneP : e ≠ .recv .publish)
    (hs : Pipeline.step p e = some p') :
    p'.recv.published = p.recv.published := by
  have ⟨_, hproj⟩ := pipe_step_send_recv_reg hneN hs
  cases e with
  | notifyForRead => exact absurd rfl hneN
  | recv re => exact recv_published_eq_of_recv_step_ne_publish (fun hc => hneP (congrArg _ hc)) hproj.1
  | h2dBegin _ => exact recv_published_eq_of_recv_step_ne_publish (by intro c; cases c) hproj.1
  | h2dIssue _ _ => exact recv_published_eq_of_recv_step_ne_publish (by intro c; cases c) hproj.1
  | h2dReady _ => exact recv_published_eq_of_recv_step_ne_publish (by intro c; cases c) hproj.1
  | send _ | d2hReady _ | h2hDone _ _ => rw [hproj.2]
  | pullWait | land _ | reclaim | reseatPrefillStaging | reseatDecodeStaging => rw [hproj.2]

theorem set_eq_self_of_getElem?_eq {α : Type} {l : List α} {i : Nat} {a : α}
    (h : l[i]? = some a) : l.set i a = l := by
  induction l generalizing i with
  | nil => simp at h
  | cons hd tl ih =>
    cases i with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at h; subst h; rfl
    | succ i => simp only [List.getElem?_cons_succ] at h; simp [ih h]

theorem replicate_none_getElem?_eq {α : Type} {n i : Nat} (h : i < n) :
    (List.replicate n (none : Option α))[i]? = some none := by
  simp [h]

/-! ## Synchronized state & transition system (`UuidMulti`) -/

/-- One request tracked across the prefill and decode `UuidTable`s and its
`PrefillDecode.Pipeline` instance. -/
structure TrackedReq where
  reqId : UuidTable.ReqId
  uuid : UuidTable.Uuid
  sendGen : Option Nat := none
  recvGen : Nat
  pipe : Pipeline
  sendRetired : Bool := false
  recvRetired : Bool := false
  deriving Repr, DecidableEq

/-- Synchronized state pairing separate producer (`prefillTable`) and consumer
(`decodeTable`) UUID registration tables with all started requests `reqs`. -/
structure UuidMultiState where
  cfg : UuidTable.Config
  prefillTable : UuidTable.State
  decodeTable : UuidTable.State
  reqs : List TrackedReq
  deriving Repr, DecidableEq

/-- Events of `UuidMulti`. -/
inductive UuidMultiEv where
  | startRead (reqId : UuidTable.ReqId) (uuid : UuidTable.Uuid)
  | notifyForRead (idx : Nat)
  | reqStep (idx : Nat) (e : Pipeline.Ev)
  | sweepSend (idx : Nat)
  | sweepRecv (idx : Nat)
  | recyclePrefill (idx : Nat)
  | recycleAll (idx : Nat)
  deriving Repr, DecidableEq

namespace UuidMulti

def init (cfg : UuidTable.Config) : UuidMultiState :=
  { cfg := cfg
    prefillTable := UuidTable.init cfg
    decodeTable := UuidTable.init cfg
    reqs := [] }

def sendEvOf : Pipeline.Ev → Option Send.Ev
  | .send se => some se
  | .d2hReady _ => some .d2hReady
  | .h2hDone _ ok => some (.h2hDone ok)
  | _ => none

def recvEvOf : Pipeline.Ev → Option Recv.Ev
  | .recv re => some re
  | .h2dBegin _ => some .h2dBegin
  | .h2dIssue _ ok => some (.h2dIssue ok)
  | .h2dReady _ => some .h2dReady
  | _ => none

def corruptAll (rs : List TrackedReq) : List TrackedReq :=
  rs.map fun t => { t with pipe := Pipeline.corruptBuffers t.pipe }

def retireMatchingRecv (uuid : UuidTable.Uuid) (rs : List TrackedReq) : List TrackedReq :=
  rs.map fun t =>
    if t.uuid == uuid && !t.recvRetired then
      { t with
        pipe := (Pipeline.step t.pipe (.recv .publish)).getD t.pipe
        recvRetired := true }
    else
      t

def step (st : UuidMultiState) : UuidMultiEv → Option UuidMultiState
  | .startRead reqId uuid =>
    match st.decodeTable.recvTable[uuid]? with
    | none => none
    | some (some inc) =>
      (UuidTable.step st.decodeTable (.startRead reqId uuid)).map fun dec' =>
        if !inc.recv.life.done then
          { st with decodeTable := dec' }
        else
          let reqs₁ := retireMatchingRecv uuid st.reqs
          if 0 < st.decodeTable.freeSlots then
            { st with
              decodeTable := dec'
              reqs := reqs₁ ++ [{ reqId := reqId, uuid := uuid, sendGen := none, recvGen := st.decodeTable.nextGen,
                                  pipe := Pipeline.initUnregistered st.cfg.numLayers }] }
          else
            { st with decodeTable := dec', reqs := reqs₁ }
    | some none =>
      (UuidTable.step st.decodeTable (.startRead reqId uuid)).map fun dec' =>
        if 0 < st.decodeTable.freeSlots then
          { st with
            decodeTable := dec'
            reqs := st.reqs ++ [{ reqId := reqId, uuid := uuid, sendGen := none, recvGen := st.decodeTable.nextGen,
                                  pipe := Pipeline.initUnregistered st.cfg.numLayers }] }
        else
          { st with decodeTable := dec' }
  | .notifyForRead idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      match t.sendGen with
      | some _ => none
      | none =>
        (UuidTable.step st.prefillTable (.notifyForRead t.reqId t.uuid)).bind fun pre' =>
          (Pipeline.step t.pipe .notifyForRead).map fun p' =>
            { st with
              prefillTable := pre'
              reqs := st.reqs.set idx
                { t with sendGen := some st.prefillTable.nextGen, pipe := p' } }
  | .reqStep idx e =>
    match e with
    | .notifyForRead => none
    | .send .publish => none
    | .recv .publish => none
    | e =>
      match st.reqs[idx]? with
      | none => none
      | some t =>
        (Pipeline.step t.pipe e).bind fun p' =>
          let preOpt : Option UuidTable.State :=
            match sendEvOf e with
            | some se =>
              if t.sendGen.isSome && !t.sendRetired then
                UuidTable.step st.prefillTable (.sendStep t.uuid se)
              else none
            | none => some st.prefillTable
          let decOpt : Option UuidTable.State :=
            match recvEvOf e with
            | some re =>
              if !t.recvRetired then
                UuidTable.step st.decodeTable (.recvStep t.uuid re)
              else none
            | none => some st.decodeTable
          preOpt.bind fun pre' =>
            decOpt.map fun dec' =>
              let reqs' := st.reqs.set idx { t with pipe := p' }
              let reqs'' :=
                if !Pipeline.isRecycleEv e && Pipeline.wroteReleased t.pipe p' then
                  corruptAll reqs'
                else reqs'
              { st with prefillTable := pre', decodeTable := dec', reqs := reqs'' }
  | .sweepSend idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if t.sendGen.isSome && !t.sendRetired then
        (UuidTable.step st.prefillTable (.sweepSend t.uuid)).bind fun pre' =>
          (Pipeline.step t.pipe (.send .publish)).map fun p' =>
            { st with
              prefillTable := pre'
              reqs := st.reqs.set idx { t with pipe := p', sendRetired := true } }
      else none
  | .sweepRecv idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if !t.recvRetired then
        (UuidTable.step st.decodeTable (.sweepRecv t.uuid)).bind fun dec' =>
          (Pipeline.step t.pipe (.recv .publish)).map fun p' =>
            { st with
              decodeTable := dec'
              reqs := st.reqs.set idx { t with pipe := p', recvRetired := true } }
      else none
  | .recyclePrefill idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if Pipeline.PrefillReleased t.pipe && t.sendRetired then
        some { st with reqs := st.reqs.set idx { t with pipe := Pipeline.recyclePrefillBufs t.pipe } }
      else none
  | .recycleAll idx =>
    match st.reqs[idx]? with
    | none => none
    | some t =>
      if Pipeline.HandedOff t.pipe && t.sendRetired && t.recvRetired then
        some { st with reqs := st.reqs.set idx { t with pipe := Pipeline.recycleAllBufs t.pipe } }
      else none

def sys (cfg : UuidTable.Config) : System UuidMultiState UuidMultiEv :=
  ⟨init cfg, step⟩

end UuidMulti

end TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

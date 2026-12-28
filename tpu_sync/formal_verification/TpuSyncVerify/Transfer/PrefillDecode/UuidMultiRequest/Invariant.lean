import TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest.Model

/-! # `UuidMultiRequest.Invariant`: inductive invariant for `UuidMulti.sys`

Part of `TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest`; the module
docstring and source map live in `UuidMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

open TpuSyncVerify
open TpuSyncVerify.Transfer.PrefillDecode

/-! ## Inductive invariant for `UuidMulti.sys` -/

structure UuidMultiInv (cfg : UuidTable.Config) (st : UuidMultiState) : Prop where
  cfg_eq : st.cfg = cfg
  pre_cfg : st.prefillTable.cfg = cfg
  dec_cfg : st.decodeTable.cfg = cfg
  pre_inv : UuidTable.Inv st.prefillTable
  dec_inv : UuidTable.Inv st.decodeTable
  pre_recv_empty : st.prefillTable.recvTable = List.replicate cfg.numUuids none
  pre_send_len : st.prefillTable.sendTable.length = cfg.numUuids
  dec_send_empty : st.decodeTable.sendTable = List.replicate cfg.numUuids none
  dec_recv_len : st.decodeTable.recvTable.length = cfg.numUuids
  reqs_inv : ∀ t ∈ st.reqs, Pipeline.Inv t.pipe ∧ t.pipe.numLayers = cfg.numLayers
  uuid_lt : ∀ t ∈ st.reqs, t.uuid < cfg.numUuids
  send_unreg : ∀ t ∈ st.reqs, t.sendGen = none →
    t.sendRetired = false ∧ t.pipe.registered = false ∧ t.pipe.send = Send.init cfg.numLayers
  send_reg : ∀ t ∈ st.reqs, t.sendGen.isSome = true → t.pipe.registered = true
  send_seated : ∀ t ∈ st.reqs, ∀ g, t.sendGen = some g → t.sendRetired = false →
    st.prefillTable.sendTable[t.uuid]? = some (some { reqId := t.reqId, gen := g, send := t.pipe.send })
  send_pub : ∀ t ∈ st.reqs,
    (t.sendRetired = false → t.pipe.send.published = none) ∧
    (t.sendRetired = true → t.pipe.send.life.done = true ∧ t.pipe.send.published ≠ none)
  send_table_owned : ∀ (u : UuidTable.Uuid) (e : UuidTable.SendEntry),
    st.prefillTable.sendTable[u]? = some (some e) →
    ∃ (idx : Nat) (t : TrackedReq), st.reqs[idx]? = some t ∧ t.uuid = u ∧ t.sendGen = some e.gen ∧ t.sendRetired = false
  active_send_unique : ∀ (i j : Nat) (t₁ t₂ : TrackedReq),
    st.reqs[i]? = some t₁ → st.reqs[j]? = some t₂ →
    t₁.sendGen.isSome = true → t₂.sendGen.isSome = true →
    t₁.sendRetired = false → t₂.sendRetired = false →
    t₁.uuid = t₂.uuid → i = j
  recv_seated : ∀ t ∈ st.reqs, t.recvRetired = false →
    st.decodeTable.recvTable[t.uuid]? = some (some { reqId := t.reqId, gen := t.recvGen, recv := t.pipe.recv })
  recv_pub : ∀ t ∈ st.reqs,
    (t.recvRetired = false → t.pipe.recv.published = none) ∧
    (t.recvRetired = true → t.pipe.recv.life.done = true ∧ t.pipe.recv.published ≠ none)
  done_recving_ok : ∀ t ∈ st.reqs,
    t.pipe.recv.published = some true → t.reqId ∈ st.decodeTable.doneRecving
  recv_table_owned : ∀ (u : UuidTable.Uuid) (e : UuidTable.RecvEntry),
    st.decodeTable.recvTable[u]? = some (some e) →
    ∃ (idx : Nat) (t : TrackedReq), st.reqs[idx]? = some t ∧ t.uuid = u ∧ t.recvGen = e.gen ∧ t.recvRetired = false
  done_recving_sound : ∀ r ∈ st.decodeTable.doneRecving,
    ∃ (idx : Nat) (t : TrackedReq), st.reqs[idx]? = some t ∧ t.reqId = r ∧ t.pipe.recv.published = some true
  done_sending_ok : ∀ t ∈ st.reqs,
    t.pipe.send.published = some true → t.reqId ∈ st.prefillTable.doneSending
  done_sending_sound : ∀ r ∈ st.prefillTable.doneSending,
    ∃ (idx : Nat) (t : TrackedReq), st.reqs[idx]? = some t ∧ t.reqId = r ∧ t.pipe.send.published = some true
  active_recv_unique : ∀ (i j : Nat) (t₁ t₂ : TrackedReq),
    st.reqs[i]? = some t₁ → st.reqs[j]? = some t₂ →
    t₁.recvRetired = false → t₂.recvRetired = false →
    t₁.uuid = t₂.uuid → i = j

/-! ## Small list & `UuidTable` projection helpers -/

private theorem set_set_same {α : Type} :
    ∀ (l : List α) (i : Nat) (a b : α), (l.set i a).set i b = l.set i b
  | [], _, _, _ => rfl
  | _ :: _, 0, _, _ => rfl
  | hd :: tl, i + 1, a, b => by
    simp only [List.set_cons_succ, set_set_same tl i a b]

private theorem insertReq_mem_self (rs : List UuidTable.ReqId) (r : UuidTable.ReqId) :
    r ∈ UuidTable.insertReq rs r := by
  unfold UuidTable.insertReq; split
  · assumption
  · exact List.mem_append_right _ List.mem_cons_self

private theorem insertReq_mem_of_mem {rs : List UuidTable.ReqId} {r x : UuidTable.ReqId}
    (h : x ∈ rs) : x ∈ UuidTable.insertReq rs r := by
  unfold UuidTable.insertReq; split
  · exact h
  · exact List.mem_append_left _ h

private theorem insertReq_mem_iff {rs : List UuidTable.ReqId} {r x : UuidTable.ReqId}
    (h : x ∈ UuidTable.insertReq rs r) : x ∈ rs ∨ x = r := by
  unfold UuidTable.insertReq at h
  split at h
  · exact Or.inl h
  · rcases List.mem_append.mp h with h | h
    · exact Or.inl h
    · exact Or.inr (List.mem_singleton.mp h)

private theorem recordRecvReport_done_mono {d f : List UuidTable.ReqId}
    {r : UuidTable.ReqId} {ok : Bool} {x : UuidTable.ReqId} (h : x ∈ d) :
    x ∈ (UuidTable.recordRecvReport d f r ok).1 := by
  unfold UuidTable.recordRecvReport; split
  · exact insertReq_mem_of_mem h
  · exact h

private theorem recordRecvReport_done_self {d f : List UuidTable.ReqId} {r : UuidTable.ReqId} :
    r ∈ (UuidTable.recordRecvReport d f r true).1 := by
  simp [UuidTable.recordRecvReport, insertReq_mem_self]

private theorem recordRecvReport_done_mem {d f : List UuidTable.ReqId}
    {r x : UuidTable.ReqId} {ok : Bool}
    (h : x ∈ (UuidTable.recordRecvReport d f r ok).1) :
    x ∈ d ∨ (ok = true ∧ x = r) := by
  unfold UuidTable.recordRecvReport at h
  split at h
  · rename_i hok
    rcases insertReq_mem_iff h with hx | hx
    · exact Or.inl hx
    · exact Or.inr ⟨hok, hx⟩
  · exact Or.inl h

private theorem recordSendReport_done_mono {d f : List UuidTable.ReqId}
    {r : UuidTable.ReqId} {ok : Bool} {x : UuidTable.ReqId} (h : x ∈ d) :
    x ∈ (UuidTable.recordSendReport d f r ok).1 := by
  unfold UuidTable.recordSendReport; split
  · exact insertReq_mem_of_mem h
  · exact h

private theorem recordSendReport_done_self {d f : List UuidTable.ReqId} {r : UuidTable.ReqId} :
    r ∈ (UuidTable.recordSendReport d f r true).1 := by
  simp [UuidTable.recordSendReport, insertReq_mem_self]

private theorem recordSendReport_done_mem {d f : List UuidTable.ReqId}
    {r x : UuidTable.ReqId} {ok : Bool}
    (h : x ∈ (UuidTable.recordSendReport d f r ok).1) :
    x ∈ d ∨ (ok = true ∧ x = r) := by
  unfold UuidTable.recordSendReport at h
  split at h
  · rename_i hok
    rcases insertReq_mem_iff h with hx | hx
    · exact Or.inl hx
    · exact Or.inr ⟨hok, hx⟩
  · exact Or.inl h

private theorem uuidTable_doneSending_eq_of_send_ne_sweep {s s' : UuidTable.State} {ev : UuidTable.Ev}
    (hs : UuidTable.step s ev = some s')
    (h : match ev with | .notifyForRead _ _ | .sendStep _ _ => True | _ => False) :
    s'.doneSending = s.doneSending := by
  cases ev <;> try exact h.elim
  all_goals dsimp only [UuidTable.step] at hs; (repeat' (split at hs)) <;> cases hs <;> rfl

private theorem uuidTable_doneRecving_eq_of_recvStep {s s' : UuidTable.State} {uuid : UuidTable.Uuid}
    {re : Recv.Ev} (hs : UuidTable.step s (.recvStep uuid re) = some s') :
    s'.doneRecving = s.doneRecving := by
  dsimp only [UuidTable.step] at hs; (repeat' (split at hs)) <;> cases hs <;> rfl

private theorem uuidTable_doneRecving_mono {s s' : UuidTable.State} {ev : UuidTable.Ev}
    (hs : UuidTable.step s ev = some s') :
    ∀ x ∈ s.doneRecving, x ∈ s'.doneRecving := by
  cases ev <;> dsimp only [UuidTable.step] at hs <;> (repeat' (split at hs)) <;> cases hs
  all_goals
    intro x hx
    first | exact hx | exact recordRecvReport_done_mono hx

private theorem uuidTable_cfg_eq {s s' : UuidTable.State} {ev : UuidTable.Ev}
    (hs : UuidTable.step s ev = some s') : s'.cfg = s.cfg := by
  cases ev <;> dsimp only [UuidTable.step] at hs <;> (repeat' (split at hs)) <;>
    cases hs <;> rfl

private theorem uuidTable_recvTable_eq_of_send {s s' : UuidTable.State} {ev : UuidTable.Ev}
    (hs : UuidTable.step s ev = some s')
    (h : match ev with | .notifyForRead _ _ | .sendStep _ _ | .sweepSend _ => True | _ => False) :
    s'.recvTable = s.recvTable := by
  cases ev <;> try exact h.elim
  all_goals dsimp only [UuidTable.step] at hs; (repeat' (split at hs)) <;> cases hs <;> rfl

private theorem uuidTable_sendTable_eq_of_recv {s s' : UuidTable.State} {ev : UuidTable.Ev}
    (hs : UuidTable.step s ev = some s')
    (h : match ev with | .recvStep _ _ | .sweepRecv _ => True | _ => False) :
    s'.sendTable = s.sendTable := by
  cases ev <;> try exact h.elim
  all_goals dsimp only [UuidTable.step] at hs; (repeat' (split at hs)) <;> cases hs <;> rfl

private theorem uuidTable_sendTable_len_of_sendStep {s s' : UuidTable.State}
    {uuid : UuidTable.Uuid} {se : Send.Ev} (hs : UuidTable.step s (.sendStep uuid se) = some s') :
    s'.sendTable.length = s.sendTable.length := by
  dsimp only [UuidTable.step] at hs; (repeat' (split at hs)) <;> cases hs <;> simp

private theorem uuidTable_recvTable_len_of_recvStep {s s' : UuidTable.State}
    {uuid : UuidTable.Uuid} {re : Recv.Ev} (hs : UuidTable.step s (.recvStep uuid re) = some s') :
    s'.recvTable.length = s.recvTable.length := by
  dsimp only [UuidTable.step] at hs; (repeat' (split at hs)) <;> cases hs <;> simp

private theorem set_getElem_lift {α : Type} {P : α → Prop} {l : List α} {idx j : Nat} {a a' x : α}
    (hget : l[idx]? = some a) (hj : l[j]? = some x)
    (heq : j = idx → x = a → P a') (hne : j ≠ idx → P x) :
    ∃ (k : Nat) (y : α), (l.set idx a')[k]? = some y ∧ P y := by
  by_cases hji : j = idx
  · subst hji; rw [hget, Option.some.injEq] at hj; subst hj
    exact ⟨j, a', List.getElem?_set_self (lt_length_of_getElem?_eq hget), heq rfl rfl⟩
  · exact ⟨j, x, by rw [List.getElem?_set_ne (Ne.symm hji)]; exact hj, hne hji⟩

private theorem unique_set_pres {rs : List TrackedReq} {idx : Nat} {t t' : TrackedReq}
    {pred : TrackedReq → Bool}
    (hget : rs[idx]? = some t)
    (hu_eq : t'.uuid = t.uuid) (hp_imp : pred t' = true → pred t = true)
    (huniq : ∀ (i j : Nat) (t₁ t₂ : TrackedReq),
      rs[i]? = some t₁ → rs[j]? = some t₂ →
      pred t₁ = true → pred t₂ = true → t₁.uuid = t₂.uuid → i = j) :
    ∀ (i j : Nat) (t₁ t₂ : TrackedReq),
      (rs.set idx t')[i]? = some t₁ → (rs.set idx t')[j]? = some t₂ →
      pred t₁ = true → pred t₂ = true → t₁.uuid = t₂.uuid → i = j := by
  intro i j t₁ t₂ h1 h2 hp1 hp2 hu
  have hl : ∀ {k : Nat} {x : TrackedReq}, (rs.set idx t')[k]? = some x → pred x = true →
      ∃ x0 : TrackedReq, rs[k]? = some x0 ∧ pred x0 = true ∧ x0.uuid = x.uuid := by
    intro k x hk hpx
    by_cases hki : k = idx
    · subst hki
      rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hk
      subst hk; exact ⟨t, hget, hp_imp hpx, hu_eq.symm⟩
    · rw [List.getElem?_set_ne (Ne.symm hki)] at hk
      exact ⟨x, hk, hpx, rfl⟩
  obtain ⟨x₁, hx₁, hp₁, hu₁⟩ := hl h1 hp1
  obtain ⟨x₂, hx₂, hp₂, hu₂⟩ := hl h2 hp2
  exact huniq i j x₁ x₂ hx₁ hx₂ hp₁ hp₂ (by rw [hu₁, hu₂, hu])

private theorem init_uuidMultiInv (cfg : UuidTable.Config) :
    UuidMultiInv cfg (UuidMulti.init cfg) where
  cfg_eq := rfl
  pre_cfg := rfl
  dec_cfg := rfl
  pre_inv := UuidTable.inv_init cfg
  dec_inv := UuidTable.inv_init cfg
  pre_recv_empty := rfl
  pre_send_len := by simp [UuidMulti.init, UuidTable.init]
  dec_send_empty := rfl
  dec_recv_len := by simp [UuidMulti.init, UuidTable.init]
  reqs_inv := fun _ h => by cases h
  uuid_lt := fun _ h => by cases h
  send_unreg := fun _ h => by cases h
  send_reg := fun _ h => by cases h
  send_seated := fun _ h => by cases h
  send_pub := fun _ h => by cases h
  send_table_owned := fun u e h => by
    simp [UuidMulti.init, UuidTable.init, List.getElem?_replicate] at h
  active_send_unique := fun _ _ _ _ h => by cases h
  recv_seated := fun _ h => by cases h
  recv_pub := fun _ h => by cases h
  done_recving_ok := fun _ h => by cases h
  recv_table_owned := fun u e h => by
    simp [UuidMulti.init, UuidTable.init, List.getElem?_replicate] at h
  done_recving_sound := fun _ h => by cases h
  done_sending_ok := fun _ h => by cases h
  done_sending_sound := fun _ h => by cases h
  active_recv_unique := fun _ _ _ _ h => by cases h

/-! ## `reqStep` and `retireMatchingRecv` characterization lemmas -/

theorem reqStep_eq_some_set {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat} {e : Pipeline.Ev}
    (h : UuidMultiInv cfg st)
    (hs : UuidMulti.step st (.reqStep idx e) = some st') :
    ∃ t p' pre' dec',
      st.reqs[idx]? = some t ∧
      Pipeline.step t.pipe e = some p' ∧
      e ≠ .notifyForRead ∧ e ≠ .send .publish ∧ e ≠ .recv .publish ∧
      (match UuidMulti.sendEvOf e with
        | some se => t.sendGen.isSome = true ∧ t.sendRetired = false ∧
            UuidTable.step st.prefillTable (.sendStep t.uuid se) = some pre'
        | none => pre' = st.prefillTable) ∧
      (match UuidMulti.recvEvOf e with
        | some re => t.recvRetired = false ∧
            UuidTable.step st.decodeTable (.recvStep t.uuid re) = some dec'
        | none => dec' = st.decodeTable) ∧
      st' = { st with prefillTable := pre', decodeTable := dec',
                      reqs := st.reqs.set idx { t with pipe := p' } } := by
  have hneN : e ≠ .notifyForRead := fun hc => by subst hc; cases hs
  have hneSP : e ≠ .send .publish := fun hc => by subst hc; cases hs
  have hneRP : e ≠ .recv .publish := fun hc => by subst hc; cases hs
  dsimp only [UuidMulti.step] at hs
  split at hs
  · cases hs
  · cases hs
  · cases hs
  · cases hget : st.reqs[idx]? with
    | none => simp only [hget] at hs; cases hs
    | some t =>
      simp only [hget] at hs
      obtain ⟨p', hp', hs'⟩ := Option.bind_eq_some_iff.mp hs
      obtain ⟨pre', hpre, hs''⟩ := Option.bind_eq_some_iff.mp hs'
      obtain ⟨dec', hdec, hs'''⟩ := Option.map_eq_some_iff.mp hs''
      have ⟨hpinv, _⟩ := h.reqs_inv t (getElem?_mem hget)
      have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hp'
      simp only [hwf, Bool.false_eq_true, ↓reduceIte] at hs'''
      refine ⟨t, p', pre', dec', rfl, hp', hneN, hneSP, hneRP, ?_, ?_, hs'''.symm⟩
      · cases hs_ev : UuidMulti.sendEvOf e with
        | none => simp only [hs_ev, Option.some.injEq] at hpre; exact hpre.symm
        | some se =>
          simp only [hs_ev] at hpre
          split at hpre
          · rename_i hc; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
            exact ⟨hc.1, hc.2, hpre⟩
          · cases hpre
      · cases hr_ev : UuidMulti.recvEvOf e with
        | none => simp only [hr_ev, Option.some.injEq] at hdec; exact hdec.symm
        | some re =>
          simp only [hr_ev] at hdec
          split at hdec
          · rename_i hc; simp only [Bool.not_eq_true'] at hc
            exact ⟨hc, hdec⟩
          · cases hdec

theorem retireMatchingRecv_spec {cfg : UuidTable.Config} {st : UuidMultiState}
    {uuid : UuidTable.Uuid} {inc : UuidTable.RecvEntry}
    (h : UuidMultiInv cfg st)
    (hinc : st.decodeTable.recvTable[uuid]? = some (some inc))
    (hdone : inc.recv.life.done = true) :
    let rs₁ := UuidMulti.retireMatchingRecv uuid st.reqs
    rs₁.length = st.reqs.length ∧
    (∀ (k : Nat), match rs₁[k]?, st.reqs[k]? with
      | some (t' : TrackedReq), some (t : TrackedReq) =>
        t'.reqId = t.reqId ∧ t'.uuid = t.uuid ∧
        t'.sendGen = t.sendGen ∧ t'.sendRetired = t.sendRetired ∧
        t'.recvGen = t.recvGen ∧
        t'.pipe.registered = t.pipe.registered ∧
        t'.pipe.send = t.pipe.send ∧
        (if t.uuid = uuid ∧ t.recvRetired = false then
          t'.recvRetired = true ∧
          t'.pipe.recv = { t.pipe.recv with published := some t.pipe.recv.life.statusOk } ∧
          Pipeline.Inv t'.pipe ∧ t'.pipe.numLayers = cfg.numLayers ∧
          t'.pipe.recv.life.done = true ∧ t'.pipe.recv.published ≠ none
        else
          t' = t)
      | none, none => True
      | _, _ => False) := by
  refine ⟨by simp [UuidMulti.retireMatchingRecv], fun k => ?_⟩
  simp only [UuidMulti.retireMatchingRecv, List.getElem?_map]
  cases hg : st.reqs[k]? with
  | none => trivial
  | some t =>
    dsimp only [Option.map_some]
    by_cases hc : (t.uuid == uuid && !t.recvRetired) = true
    · simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hc
      have hseat := h.recv_seated t (getElem?_mem hg) hc.2
      rw [hc.1, hinc, Option.some.injEq, Option.some.injEq] at hseat
      have htdone : t.pipe.recv.life.done = true := by
        have := congrArg UuidTable.RecvEntry.recv hseat
        dsimp only at this; rw [← this]; exact hdone
      have hpubn := (h.recv_pub t (getElem?_mem hg)).1 hc.2
      have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hg)
      have hstep : Pipeline.step t.pipe (.recv .publish) =
          some { t.pipe with recv := { t.pipe.recv with published := some t.pipe.recv.life.statusOk } } := by
        simp [Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish, htdone, hpubn]
      have hcb : (t.uuid == uuid && !t.recvRetired) = true := by simp [hc.1, hc.2]
      simp only [hcb, ↓reduceIte, hstep, Option.getD_some]
      split
      · exact ⟨trivial, trivial, trivial, trivial, trivial, trivial, trivial, trivial, trivial,
          Pipeline.step_inv hpinv hstep, (Pipeline.step_numLayers hstep).trans hpn, htdone, by simp⟩
      · contradiction
    · have hnc : ¬(t.uuid = uuid ∧ t.recvRetired = false) := fun ⟨h1, h2⟩ => hc (by simp [h1, h2])
      simp only [hc, Bool.false_eq_true, ↓reduceIte]
      split
      · contradiction
      · simp

/-! ## Shared invariant frame helpers -/

/-- Updating `prefillTable` and entry `idx` without changing `decodeTable` or
receive-side fields of `reqs[idx]`. -/
private theorem inv_set_send {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t t' : TrackedReq} {pre' : UuidTable.State}
    (h : UuidMultiInv cfg st) (hget : st.reqs[idx]? = some t)
    (hrid : t'.reqId = t.reqId) (hu : t'.uuid = t.uuid)
    (hgen : t'.recvGen = t.recvGen) (hret : t'.recvRetired = t.recvRetired)
    (hrecv : t'.pipe.recv = t.pipe.recv)
    (hpre_cfg : pre'.cfg = cfg) (hpre_inv : UuidTable.Inv pre')
    (hpre_rt : pre'.recvTable = List.replicate cfg.numUuids none)
    (hpre_sl : pre'.sendTable.length = cfg.numUuids)
    (hpinv : Pipeline.Inv t'.pipe) (hpn : t'.pipe.numLayers = cfg.numLayers)
    (h_unreg : t'.sendGen = none →
      t'.sendRetired = false ∧ t'.pipe.registered = false ∧ t'.pipe.send = Send.init cfg.numLayers)
    (h_reg : t'.sendGen.isSome = true → t'.pipe.registered = true)
    (h_pub : (t'.sendRetired = false → t'.pipe.send.published = none) ∧
      (t'.sendRetired = true → t'.pipe.send.life.done = true ∧ t'.pipe.send.published ≠ none))
    (h_seated : ∀ x ∈ st.reqs.set idx t', ∀ g, x.sendGen = some g → x.sendRetired = false →
      pre'.sendTable[x.uuid]? = some (some { reqId := x.reqId, gen := g, send := x.pipe.send }))
    (h_owned : ∀ (u : UuidTable.Uuid) (e : UuidTable.SendEntry),
      pre'.sendTable[u]? = some (some e) →
      ∃ (j : Nat) (x : TrackedReq), (st.reqs.set idx t')[j]? = some x ∧
        x.uuid = u ∧ x.sendGen = some e.gen ∧ x.sendRetired = false)
    (h_uniq : ∀ (i j : Nat) (t₁ t₂ : TrackedReq),
      (st.reqs.set idx t')[i]? = some t₁ → (st.reqs.set idx t')[j]? = some t₂ →
      t₁.sendGen.isSome = true → t₂.sendGen.isSome = true →
      t₁.sendRetired = false → t₂.sendRetired = false →
      t₁.uuid = t₂.uuid → i = j)
    (h_ds_ok : ∀ x ∈ st.reqs.set idx t',
      x.pipe.send.published = some true → x.reqId ∈ pre'.doneSending)
    (h_ds_snd : ∀ r ∈ pre'.doneSending,
      ∃ (j : Nat) (x : TrackedReq), (st.reqs.set idx t')[j]? = some x ∧
        x.reqId = r ∧ x.pipe.send.published = some true) :
    UuidMultiInv cfg { st with prefillTable := pre', reqs := st.reqs.set idx t' } where
  cfg_eq := h.cfg_eq
  pre_cfg := hpre_cfg
  dec_cfg := h.dec_cfg
  pre_inv := hpre_inv
  dec_inv := h.dec_inv
  pre_recv_empty := hpre_rt
  pre_send_len := hpre_sl
  dec_send_empty := h.dec_send_empty
  dec_recv_len := h.dec_recv_len
  reqs_inv x hx := by
    rcases mem_set_cases hx with rfl | hx
    · exact ⟨hpinv, hpn⟩
    · exact h.reqs_inv x hx
  uuid_lt x hx := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hu]; exact h.uuid_lt t (getElem?_mem hget)
    · exact h.uuid_lt x hx
  send_unreg x hx hxg := by
    rcases mem_set_cases hx with rfl | hx
    · exact h_unreg hxg
    · exact h.send_unreg x hx hxg
  send_reg x hx hxg := by
    rcases mem_set_cases hx with rfl | hx
    · exact h_reg hxg
    · exact h.send_reg x hx hxg
  send_seated := h_seated
  send_pub x hx := by
    rcases mem_set_cases hx with rfl | hx
    · exact h_pub
    · exact h.send_pub x hx
  send_table_owned := h_owned
  active_send_unique := h_uniq
  recv_seated x hx hnr := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hrid, hu, hgen, hrecv]; exact h.recv_seated t (getElem?_mem hget) (hret ▸ hnr)
    · exact h.recv_seated x hx hnr
  recv_pub x hx := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hret, hrecv]; exact h.recv_pub t (getElem?_mem hget)
    · exact h.recv_pub x hx
  done_recving_ok x hx hp := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hrid]; exact h.done_recving_ok t (getElem?_mem hget) (hrecv ▸ hp)
    · exact h.done_recving_ok x hx hp
  recv_table_owned u e hue := by
    obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.recv_table_owned u e hue
    exact set_getElem_lift hget hj
      (fun _ heq => by subst heq; exact ⟨by rw [hu, hxu], by rw [hgen, hxg], by rw [hret, hxr]⟩)
      (fun _ => ⟨hxu, hxg, hxr⟩)
  done_recving_sound r hr := by
    obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_recving_sound r hr
    exact set_getElem_lift hget hj
      (fun _ heq => by subst heq; exact ⟨by rw [hrid, hrid_x], by rw [hrecv, hp]⟩)
      (fun _ => ⟨hrid_x, hp⟩)
  done_sending_ok := h_ds_ok
  done_sending_sound := h_ds_snd
  active_recv_unique i j t₁ t₂ h1 h2 hnr1 hnr2 hu' :=
    unique_set_pres (t' := t') (pred := fun x => !x.recvRetired) hget hu
      (fun hp => by simp [hret] at hp; simp [hp])
      (fun i j a b h1 h2 hp1 hp2 hu => by
        simp only [Bool.not_eq_true'] at hp1 hp2
        exact h.active_recv_unique i j a b h1 h2 hp1 hp2 hu)
      i j t₁ t₂ h1 h2 (by simp [hnr1]) (by simp [hnr2]) hu'

/-- Updating `decodeTable` and entry `idx` without changing `prefillTable` or
send-side fields of `reqs[idx]`. -/
private theorem inv_set_recv {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t t' : TrackedReq} {dec' : UuidTable.State}
    (h : UuidMultiInv cfg st) (hget : st.reqs[idx]? = some t)
    (hrid : t'.reqId = t.reqId) (hu : t'.uuid = t.uuid)
    (hsg : t'.sendGen = t.sendGen) (hsr : t'.sendRetired = t.sendRetired)
    (hreg : t'.pipe.registered = t.pipe.registered)
    (hsend : t'.pipe.send = t.pipe.send)
    (hdec_cfg : dec'.cfg = cfg) (hdec_inv : UuidTable.Inv dec')
    (hdec_st : dec'.sendTable = List.replicate cfg.numUuids none)
    (hdec_rl : dec'.recvTable.length = cfg.numUuids)
    (hpinv : Pipeline.Inv t'.pipe) (hpn : t'.pipe.numLayers = cfg.numLayers)
    (h_seated : ∀ x ∈ st.reqs.set idx t', x.recvRetired = false →
      dec'.recvTable[x.uuid]? = some (some { reqId := x.reqId, gen := x.recvGen, recv := x.pipe.recv }))
    (h_pub : (t'.recvRetired = false → t'.pipe.recv.published = none) ∧
      (t'.recvRetired = true → t'.pipe.recv.life.done = true ∧ t'.pipe.recv.published ≠ none))
    (h_owned : ∀ (u : UuidTable.Uuid) (e : UuidTable.RecvEntry),
      dec'.recvTable[u]? = some (some e) →
      ∃ (j : Nat) (x : TrackedReq), (st.reqs.set idx t')[j]? = some x ∧
        x.uuid = u ∧ x.recvGen = e.gen ∧ x.recvRetired = false)
    (h_uniq : ∀ (i j : Nat) (t₁ t₂ : TrackedReq),
      (st.reqs.set idx t')[i]? = some t₁ → (st.reqs.set idx t')[j]? = some t₂ →
      t₁.recvRetired = false → t₂.recvRetired = false →
      t₁.uuid = t₂.uuid → i = j)
    (h_dr_ok : ∀ x ∈ st.reqs.set idx t',
      x.pipe.recv.published = some true → x.reqId ∈ dec'.doneRecving)
    (h_dr_snd : ∀ r ∈ dec'.doneRecving,
      ∃ (j : Nat) (x : TrackedReq), (st.reqs.set idx t')[j]? = some x ∧
        x.reqId = r ∧ x.pipe.recv.published = some true) :
    UuidMultiInv cfg { st with decodeTable := dec', reqs := st.reqs.set idx t' } where
  cfg_eq := h.cfg_eq
  pre_cfg := h.pre_cfg
  dec_cfg := hdec_cfg
  pre_inv := h.pre_inv
  dec_inv := hdec_inv
  pre_recv_empty := h.pre_recv_empty
  pre_send_len := h.pre_send_len
  dec_send_empty := hdec_st
  dec_recv_len := hdec_rl
  reqs_inv x hx := by
    rcases mem_set_cases hx with rfl | hx
    · exact ⟨hpinv, hpn⟩
    · exact h.reqs_inv x hx
  uuid_lt x hx := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hu]; exact h.uuid_lt t (getElem?_mem hget)
    · exact h.uuid_lt x hx
  send_unreg x hx hxg := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hsr, hreg, hsend]; exact h.send_unreg t (getElem?_mem hget) (hsg ▸ hxg)
    · exact h.send_unreg x hx hxg
  send_reg x hx hxg := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hreg]; exact h.send_reg t (getElem?_mem hget) (hsg ▸ hxg)
    · exact h.send_reg x hx hxg
  send_seated x hx g hxg hxr := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hrid, hu, hsend]; exact h.send_seated t (getElem?_mem hget) g (hsg ▸ hxg) (hsr ▸ hxr)
    · exact h.send_seated x hx g hxg hxr
  send_pub x hx := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hsr, hsend]; exact h.send_pub t (getElem?_mem hget)
    · exact h.send_pub x hx
  send_table_owned u e hue := by
    obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.send_table_owned u e hue
    exact set_getElem_lift hget hj
      (fun _ heq => by subst heq; exact ⟨by rw [hu, hxu], by rw [hsg, hxg], by rw [hsr, hxr]⟩)
      (fun _ => ⟨hxu, hxg, hxr⟩)
  active_send_unique i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu' :=
    unique_set_pres (t' := t') (pred := fun x => x.sendGen.isSome && !x.sendRetired) hget hu
      (fun hp => by simp [hsg, hsr] at hp; simp [hp])
      (fun i j a b h1 h2 hp1 hp2 hu => by
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hp1 hp2
        exact h.active_send_unique i j a b h1 h2 hp1.1 hp2.1 hp1.2 hp2.2 hu)
      i j t₁ t₂ h1 h2 (by simp [hsg1, hsr1]) (by simp [hsg2, hsr2]) hu'
  recv_seated := h_seated
  recv_pub x hx := by
    rcases mem_set_cases hx with rfl | hx
    · exact h_pub
    · exact h.recv_pub x hx
  done_recving_ok := h_dr_ok
  recv_table_owned := h_owned
  done_recving_sound := h_dr_snd
  done_sending_ok x hx hp := by
    rcases mem_set_cases hx with rfl | hx
    · rw [hrid]; exact h.done_sending_ok t (getElem?_mem hget) (hsend ▸ hp)
    · exact h.done_sending_ok x hx hp
  done_sending_sound r hr := by
    obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_sending_sound r hr
    exact set_getElem_lift hget hj
      (fun _ heq => by subst heq; exact ⟨by rw [hrid, hrid_x], by rw [hsend, hp]⟩)
      (fun _ => ⟨hrid_x, hp⟩)
  active_recv_unique := h_uniq

/-- Updating only `reqs[idx].pipe` while keeping `send`, `recv`, `registered`,
and both UUID tables unchanged. -/
private theorem inv_set_pipe {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t : TrackedReq} {p' : Pipeline}
    (h : UuidMultiInv cfg st) (hget : st.reqs[idx]? = some t)
    (hpinv : Pipeline.Inv p') (hpn : p'.numLayers = cfg.numLayers)
    (hs_eq : p'.send = t.pipe.send) (hr_eq : p'.recv = t.pipe.recv)
    (hreg_eq : p'.registered = t.pipe.registered) :
    UuidMultiInv cfg { st with reqs := st.reqs.set idx { t with pipe := p' } } := by
  let t' : TrackedReq := { t with pipe := p' }
  exact inv_set_send (t' := t') h hget rfl rfl rfl rfl hr_eq
    h.pre_cfg h.pre_inv h.pre_recv_empty h.pre_send_len hpinv hpn
    (fun hxg => by have hsu := h.send_unreg t (getElem?_mem hget) hxg; exact ⟨hsu.1, hreg_eq.trans hsu.2.1, hs_eq.trans hsu.2.2⟩)
    (fun hxg => hreg_eq.trans (h.send_reg t (getElem?_mem hget) hxg))
    (by dsimp only [t']; rw [hs_eq]; exact h.send_pub t (getElem?_mem hget))
    (fun x hx g hxg hxr => by
      rcases mem_set_cases hx with rfl | hx
      · dsimp only [t'] at hxg hxr ⊢; rw [hs_eq]; exact h.send_seated t (getElem?_mem hget) g hxg hxr
      · exact h.send_seated x hx g hxg hxr)
    (fun u e hue => by
      obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.send_table_owned u e hue
      exact set_getElem_lift hget hj (fun _ heq => by subst heq; exact ⟨hxu, hxg, hxr⟩)
        (fun _ => ⟨hxu, hxg, hxr⟩))
    (fun i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu =>
      unique_set_pres (t' := t') (pred := fun x => x.sendGen.isSome && !x.sendRetired) hget rfl
        (fun hp => hp)
        (fun i j a b h1 h2 hp1 hp2 hu => by
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hp1 hp2
          exact h.active_send_unique i j a b h1 h2 hp1.1 hp2.1 hp1.2 hp2.2 hu)
        i j t₁ t₂ h1 h2 (by simp [hsg1, hsr1]) (by simp [hsg2, hsr2]) hu)
    (fun x hx hp => by
      rcases mem_set_cases hx with rfl | hx
      · exact h.done_sending_ok t (getElem?_mem hget) (hs_eq ▸ hp)
      · exact h.done_sending_ok x hx hp)
    (fun r hr => by
      obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_sending_sound r hr
      exact set_getElem_lift hget hj
        (fun _ heq => by subst heq; exact ⟨hrid_x, by dsimp only [t']; rw [hs_eq, hp]⟩)
        (fun _ => ⟨hrid_x, hp⟩))

/-! ## `startRead` decomposition helpers -/

private theorem inv_with_failedRecving {cfg : UuidTable.Config} {st : UuidMultiState}
    {dec' : UuidTable.State} (h : UuidMultiInv cfg st)
    (hcfg : dec'.cfg = cfg) (hinv : UuidTable.Inv dec')
    (hrt : dec'.recvTable = st.decodeTable.recvTable)
    (hst : dec'.sendTable = st.decodeTable.sendTable)
    (hdr : dec'.doneRecving = st.decodeTable.doneRecving) :
    UuidMultiInv cfg { st with decodeTable := dec' } :=
  ⟨h.cfg_eq, h.pre_cfg, hcfg, h.pre_inv, hinv, h.pre_recv_empty, h.pre_send_len,
   hst ▸ h.dec_send_empty, hrt ▸ h.dec_recv_len, h.reqs_inv, h.uuid_lt,
   h.send_unreg, h.send_reg, h.send_seated, h.send_pub, h.send_table_owned,
   h.active_send_unique, hrt ▸ h.recv_seated, h.recv_pub, hdr ▸ h.done_recving_ok,
   hrt ▸ h.recv_table_owned, hdr ▸ h.done_recving_sound,
   h.done_sending_ok, h.done_sending_sound, h.active_recv_unique⟩

/-- Retire a settled receive incumbent `inc` at `uuid`, leaving `freeSlots` and
`nextGen` untouched and allowing any `failedRecving'`. -/
private theorem inv_retireIncumbent {cfg : UuidTable.Config} {st : UuidMultiState}
    {uuid : UuidTable.Uuid} {inc : UuidTable.RecvEntry}
    {failedRecving' : List UuidTable.ReqId}
    (h : UuidMultiInv cfg st)
    (hget : st.decodeTable.recvTable[uuid]? = some (some inc))
    (hdone : inc.recv.life.done = true) :
    let rep := UuidTable.recordRecvReport st.decodeTable.doneRecving
      st.decodeTable.failedRecving inc.reqId inc.recv.life.statusOk
    UuidMultiInv cfg
      { st with
        decodeTable := { st.decodeTable with
          recvTable := st.decodeTable.recvTable.set uuid none
          doneRecving := rep.1
          failedRecving := failedRecving' }
        reqs := UuidMulti.retireMatchingRecv uuid st.reqs } := by
  have hult : uuid < cfg.numUuids := h.dec_recv_len ▸ lt_length_of_getElem?_eq hget
  have hinc_inv := h.dec_inv.recv_inv inc (getElem?_mem hget)
  have hfalse : UuidTable.slotHasStaging (some inc) = false := by
    simp [UuidTable.slotHasStaging, hinc_inv.life.staging, hdone]
  let rep := UuidTable.recordRecvReport st.decodeTable.doneRecving
    st.decodeTable.failedRecving inc.reqId inc.recv.life.statusOk
  let dec' : UuidTable.State :=
    { st.decodeTable with
      recvTable := st.decodeTable.recvTable.set uuid none
      doneRecving := rep.1
      failedRecving := failedRecving' }
  have hdec_inv : UuidTable.Inv dec' :=
    ⟨by dsimp only [dec']; rw [UuidTable.activeStaging_set_from_false hget hfalse]
        simp [UuidTable.slotHasStaging, h.dec_inv.slots],
     fun e he => by
       rcases mem_set_cases he with h_eq | he
       · cases h_eq
       · exact h.dec_inv.recv_inv e he,
     h.dec_inv.send_inv⟩
  let rs₁ := UuidMulti.retireMatchingRecv uuid st.reqs
  have hspec := retireMatchingRecv_spec h hget hdone
  have hlen_rs₁ : rs₁.length = st.reqs.length := hspec.1
  have hsp_k : ∀ (k : Nat) (t' t : TrackedReq), rs₁[k]? = some t' → st.reqs[k]? = some t →
      t'.reqId = t.reqId ∧ t'.uuid = t.uuid ∧
      t'.sendGen = t.sendGen ∧ t'.sendRetired = t.sendRetired ∧
      t'.recvGen = t.recvGen ∧
      t'.pipe.registered = t.pipe.registered ∧
      t'.pipe.send = t.pipe.send ∧
      (if t.uuid = uuid ∧ t.recvRetired = false then
        t'.recvRetired = true ∧
        t'.pipe.recv = { t.pipe.recv with published := some t.pipe.recv.life.statusOk } ∧
        Pipeline.Inv t'.pipe ∧ t'.pipe.numLayers = cfg.numLayers ∧
        t'.pipe.recv.life.done = true ∧ t'.pipe.recv.published ≠ none
      else t' = t) := by
    intro k t' t hk hgk
    have hsp := hspec.2 k
    change (match rs₁[k]?, st.reqs[k]? with
      | some (a : TrackedReq), some (b : TrackedReq) => _
      | none, none => True | _, _ => False) at hsp
    simp only [hk, hgk] at hsp; exact hsp
  have hmem_rs₁ : ∀ t' ∈ rs₁, ∃ (k : Nat) (t : TrackedReq), rs₁[k]? = some t' ∧ st.reqs[k]? = some t := by
    intro t' ht'
    obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp ht'
    have hsp := hspec.2 k
    change (match rs₁[k]?, st.reqs[k]? with
      | some (a : TrackedReq), some (b : TrackedReq) => _
      | none, none => True | _, _ => False) at hsp
    simp only [hk] at hsp
    cases hgk : st.reqs[k]? with
    | none => simp only [hgk] at hsp
    | some t => exact ⟨k, t, hk, hgk⟩
  refine ⟨h.cfg_eq, h.pre_cfg, h.dec_cfg, h.pre_inv, hdec_inv, h.pre_recv_empty,
    h.pre_send_len, h.dec_send_empty, by dsimp only [dec']; rw [List.length_set]; exact h.dec_recv_len,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hlast := (hsp_k k x t hk hgk).2.2.2.2.2.2.2
    split at hlast
    · exact ⟨hlast.2.2.1, hlast.2.2.2.1⟩
    · rw [hlast]; exact h.reqs_inv t (getElem?_mem hgk)
  · intro x hx; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    rw [(hsp_k k x t hk hgk).2.1]; exact h.uuid_lt t (getElem?_mem hgk)
  · intro x hx hsg; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hsp := hsp_k k x t hk hgk
    have hsu := h.send_unreg t (getElem?_mem hgk) (hsp.2.2.1.symm.trans hsg)
    exact ⟨hsp.2.2.2.1.trans hsu.1, hsp.2.2.2.2.2.1.trans hsu.2.1, hsp.2.2.2.2.2.2.1.trans hsu.2.2⟩
  · intro x hx hsg; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hsp := hsp_k k x t hk hgk
    rw [hsp.2.2.2.2.2.1]; exact h.send_reg t (getElem?_mem hgk) (hsp.2.2.1 ▸ hsg)
  · intro x hx g hsg hsr; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hsp := hsp_k k x t hk hgk
    rw [hsp.2.1, hsp.1, hsp.2.2.2.2.2.2.1]
    exact h.send_seated t (getElem?_mem hgk) g (hsp.2.2.1 ▸ hsg) (hsp.2.2.2.1 ▸ hsr)
  · intro x hx; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hsp := hsp_k k x t hk hgk
    rw [hsp.2.2.2.1, hsp.2.2.2.2.2.2.1]; exact h.send_pub t (getElem?_mem hgk)
  · intro u e hue
    obtain ⟨idx, t, hidx, hu, hsg, hsr⟩ := h.send_table_owned u e hue
    have hlt_r : idx < rs₁.length := hlen_rs₁.symm ▸ lt_length_of_getElem?_eq hidx
    have hgk : rs₁[idx]? = some rs₁[idx] := List.getElem?_eq_getElem hlt_r
    have hsp := hsp_k idx rs₁[idx] t hgk hidx
    exact ⟨idx, rs₁[idx], hgk, hsp.2.1.trans hu, hsp.2.2.1.trans hsg, hsp.2.2.2.1.trans hsr⟩
  · intro i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu
    have hlt1 : i < st.reqs.length := hlen_rs₁ ▸ lt_length_of_getElem?_eq h1
    have hlt2 : j < st.reqs.length := hlen_rs₁ ▸ lt_length_of_getElem?_eq h2
    have hg1 : st.reqs[i]? = some st.reqs[i] := List.getElem?_eq_getElem hlt1
    have hg2 : st.reqs[j]? = some st.reqs[j] := List.getElem?_eq_getElem hlt2
    have hsp1 := hsp_k i t₁ st.reqs[i] h1 hg1
    have hsp2 := hsp_k j t₂ st.reqs[j] h2 hg2
    exact h.active_send_unique i j st.reqs[i] st.reqs[j] hg1 hg2
      (hsp1.2.2.1 ▸ hsg1) (hsp2.2.2.1 ▸ hsg2)
      (hsp1.2.2.2.1 ▸ hsr1) (hsp2.2.2.2.1 ▸ hsr2)
      (hsp1.2.1.symm.trans (hu.trans hsp2.2.1))
  · intro x hx hnr; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hlast := (hsp_k k x t hk hgk).2.2.2.2.2.2.2
    by_cases hc : t.uuid = uuid ∧ t.recvRetired = false
    · simp only [hc, and_self, ↓reduceIte] at hlast; rw [hlast.1] at hnr; cases hnr
    · simp only [hc, ↓reduceIte] at hlast; rw [hlast] at hnr ⊢
      have hne_u : t.uuid ≠ uuid := fun heq => hc ⟨heq, hnr⟩
      dsimp only [dec']; rw [List.getElem?_set_ne (Ne.symm hne_u)]
      exact h.recv_seated t (getElem?_mem hgk) hnr
  · intro x hx; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hlast := (hsp_k k x t hk hgk).2.2.2.2.2.2.2
    by_cases hc : t.uuid = uuid ∧ t.recvRetired = false
    · simp only [hc, and_self, ↓reduceIte] at hlast
      exact ⟨fun hnr => (by rw [hlast.1] at hnr; cases hnr),
        fun _ => ⟨hlast.2.2.2.2.1, hlast.2.2.2.2.2⟩⟩
    · simp only [hc, ↓reduceIte] at hlast; rw [hlast]; exact h.recv_pub t (getElem?_mem hgk)
  · intro x hx hpub; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hsp := hsp_k k x t hk hgk
    have hlast := hsp.2.2.2.2.2.2.2
    by_cases hc : t.uuid = uuid ∧ t.recvRetired = false
    · simp only [hc, and_self, ↓reduceIte] at hlast
      have hseat := h.recv_seated t (getElem?_mem hgk) hc.2
      rw [hc.1, hget, Option.some.injEq, Option.some.injEq] at hseat
      have hok : inc.recv.life.statusOk = true := by
        rw [hlast.2.1] at hpub; simp only [Option.some.injEq] at hpub
        simpa [congrArg UuidTable.RecvEntry.recv hseat] using hpub
      have hreq_eq : x.reqId = inc.reqId := by
        rw [hsp.1, congrArg UuidTable.RecvEntry.reqId hseat]
      change x.reqId ∈ rep.1
      rw [hreq_eq]; dsimp only [rep]; rw [hok]; exact recordRecvReport_done_self
    · simp only [hc, ↓reduceIte] at hlast; rw [hlast] at hpub ⊢
      exact recordRecvReport_done_mono (h.done_recving_ok t (getElem?_mem hgk) hpub)
  · intro u e hue
    by_cases hu : u = uuid
    · subst hu; dsimp only [dec'] at hue
      rw [List.getElem?_set_self (h.dec_recv_len ▸ hult)] at hue; cases hue
    · dsimp only [dec'] at hue; rw [List.getElem?_set_ne (Ne.symm hu)] at hue
      obtain ⟨idx, t, hidx, htu, hgen, htnr⟩ := h.recv_table_owned u e hue
      have hlt_r : idx < rs₁.length := hlen_rs₁.symm ▸ lt_length_of_getElem?_eq hidx
      have hgk : rs₁[idx]? = some rs₁[idx] := List.getElem?_eq_getElem hlt_r
      have hlast := (hsp_k idx rs₁[idx] t hgk hidx).2.2.2.2.2.2.2
      have hnc : ¬(t.uuid = uuid ∧ t.recvRetired = false) := fun hc => hu (htu.symm.trans hc.1)
      simp only [hnc, ↓reduceIte] at hlast
      exact ⟨idx, t, by rw [hgk, hlast], htu, hgen, htnr⟩
  · intro r hr
    rcases recordRecvReport_done_mem hr with hr_old | ⟨hok, rfl⟩
    · obtain ⟨idx, t, hidx, hrid, hpub⟩ := h.done_recving_sound r hr_old
      have hlt_r : idx < rs₁.length := hlen_rs₁.symm ▸ lt_length_of_getElem?_eq hidx
      have hgk : rs₁[idx]? = some rs₁[idx] := List.getElem?_eq_getElem hlt_r
      have hlast := (hsp_k idx rs₁[idx] t hgk hidx).2.2.2.2.2.2.2
      have hnc : ¬(t.uuid = uuid ∧ t.recvRetired = false) := fun ⟨_, hnr⟩ => by
        have := (h.recv_pub t (getElem?_mem hidx)).1 hnr; rw [hpub] at this; cases this
      simp only [hnc, ↓reduceIte] at hlast
      exact ⟨idx, t, by rw [hgk, hlast], hrid, hpub⟩
    · obtain ⟨idx, t, hidx, htu, _, htnr⟩ := h.recv_table_owned uuid inc hget
      have hseat := h.recv_seated t (getElem?_mem hidx) htnr
      rw [htu, hget, Option.some.injEq, Option.some.injEq] at hseat
      have hlt_r : idx < rs₁.length := hlen_rs₁.symm ▸ lt_length_of_getElem?_eq hidx
      have hgk : rs₁[idx]? = some rs₁[idx] := List.getElem?_eq_getElem hlt_r
      have hsp := hsp_k idx rs₁[idx] t hgk hidx
      have hlast := hsp.2.2.2.2.2.2.2
      have hc : t.uuid = uuid ∧ t.recvRetired = false := ⟨htu, htnr⟩
      simp only [hc, and_self, ↓reduceIte] at hlast
      refine ⟨idx, rs₁[idx], hgk,
        by rw [hsp.1]; exact (congrArg UuidTable.RecvEntry.reqId hseat).symm, ?_⟩
      rw [hlast.2.1]; dsimp only
      rw [show t.pipe.recv.life.statusOk = inc.recv.life.statusOk from by
        have := congrArg UuidTable.RecvEntry.recv hseat; dsimp only at this; rw [this], hok]
  · intro x hx hp; obtain ⟨k, t, hk, hgk⟩ := hmem_rs₁ x hx
    have hsp := hsp_k k x t hk hgk
    rw [hsp.1]; exact h.done_sending_ok t (getElem?_mem hgk) (hsp.2.2.2.2.2.2.1 ▸ hp)
  · intro r hr
    obtain ⟨idx, t, hidx, hrid, hpub⟩ := h.done_sending_sound r hr
    have hlt_r : idx < rs₁.length := hlen_rs₁.symm ▸ lt_length_of_getElem?_eq hidx
    have hgk : rs₁[idx]? = some rs₁[idx] := List.getElem?_eq_getElem hlt_r
    have hsp := hsp_k idx rs₁[idx] t hgk hidx
    exact ⟨idx, rs₁[idx], hgk, hsp.1.trans hrid, by rw [hsp.2.2.2.2.2.2.1]; exact hpub⟩
  · intro i j t₁ t₂ h1 h2 hnr1 hnr2 hu
    have hlt1 : i < st.reqs.length := hlen_rs₁ ▸ lt_length_of_getElem?_eq h1
    have hlt2 : j < st.reqs.length := hlen_rs₁ ▸ lt_length_of_getElem?_eq h2
    have hg1 : st.reqs[i]? = some st.reqs[i] := List.getElem?_eq_getElem hlt1
    have hg2 : st.reqs[j]? = some st.reqs[j] := List.getElem?_eq_getElem hlt2
    have hl1 := (hsp_k i t₁ st.reqs[i] h1 hg1).2.2.2.2.2.2.2
    have hl2 := (hsp_k j t₂ st.reqs[j] h2 hg2).2.2.2.2.2.2.2
    have ho1 : t₁ = st.reqs[i] := by
      by_cases hc : st.reqs[i].uuid = uuid ∧ st.reqs[i].recvRetired = false
      · simp only [hc, and_self, ↓reduceIte] at hl1; rw [hl1.1] at hnr1; cases hnr1
      · simp only [hc, ↓reduceIte] at hl1; exact hl1
    have ho2 : t₂ = st.reqs[j] := by
      by_cases hc : st.reqs[j].uuid = uuid ∧ st.reqs[j].recvRetired = false
      · simp only [hc, and_self, ↓reduceIte] at hl2; rw [hl2.1] at hnr2; cases hnr2
      · simp only [hc, ↓reduceIte] at hl2; exact hl2
    subst ho1 ho2
    exact h.active_recv_unique i j _ _ hg1 hg2 hnr1 hnr2 hu

/-- Spawn a fresh unregistered `TrackedReq` into an empty `recvTable[uuid]`
slot when `0 < freeSlots`. -/
private theorem inv_spawnReq {cfg : UuidTable.Config} {st : UuidMultiState}
    {reqId : UuidTable.ReqId} {uuid : UuidTable.Uuid}
    (h : UuidMultiInv cfg st)
    (hget : st.decodeTable.recvTable[uuid]? = some none)
    (hfree : 0 < st.decodeTable.freeSlots) :
    let entry : UuidTable.RecvEntry :=
      { reqId, gen := st.decodeTable.nextGen, recv := Recv.initLoad cfg.numLayers }
    let newT : TrackedReq :=
      { reqId, uuid, sendGen := none, recvGen := st.decodeTable.nextGen,
        pipe := Pipeline.initUnregistered cfg.numLayers }
    UuidMultiInv cfg
      { st with
        decodeTable := { st.decodeTable with
          freeSlots := st.decodeTable.freeSlots - 1
          nextGen := st.decodeTable.nextGen + 1
          recvTable := st.decodeTable.recvTable.set uuid (some entry) }
        reqs := st.reqs ++ [newT] } := by
  have hult : uuid < cfg.numUuids := h.dec_recv_len ▸ lt_length_of_getElem?_eq hget
  let entry : UuidTable.RecvEntry :=
    { reqId, gen := st.decodeTable.nextGen, recv := Recv.initLoad cfg.numLayers }
  let newT : TrackedReq :=
    { reqId, uuid, sendGen := none, recvGen := st.decodeTable.nextGen,
      pipe := Pipeline.initUnregistered cfg.numLayers }
  let dec' : UuidTable.State :=
    { st.decodeTable with
      freeSlots := st.decodeTable.freeSlots - 1
      nextGen := st.decodeTable.nextGen + 1
      recvTable := st.decodeTable.recvTable.set uuid (some entry) }
  have hdec_inv : UuidTable.Inv dec' :=
    ⟨by dsimp only [dec']; rw [UuidTable.activeStaging_set_from_false hget rfl]
        have := h.dec_inv.slots; simp [UuidTable.slotHasStaging, entry, Recv.initLoad]; omega,
     fun e he => by
       rcases mem_set_cases he with h_eq | he
       · cases h_eq; exact Recv.inv_initLoad cfg.numLayers
       · exact h.dec_inv.recv_inv e he,
     h.dec_inv.send_inv⟩
  have hno_unret : ∀ t ∈ st.reqs, t.recvRetired = false → t.uuid ≠ uuid := fun t ht hnr heq => by
    have hseat := h.recv_seated t ht hnr; rw [heq, hget] at hseat; cases hseat
  have hlt_of_append : ∀ {k : Nat} {x : TrackedReq},
      (st.reqs ++ [newT])[k]? = some x → x ≠ newT → k < st.reqs.length := by
    intro k x hk hne
    by_cases hlt : k < st.reqs.length
    · exact hlt
    · exfalso; rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hk
      cases hd : k - st.reqs.length with
      | zero => rw [hd] at hk; simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; exact hne hk.symm
      | succ _ => rw [hd] at hk; cases hk
  refine ⟨h.cfg_eq, h.pre_cfg, h.dec_cfg, h.pre_inv, hdec_inv, h.pre_recv_empty,
    h.pre_send_len, h.dec_send_empty, by dsimp only [dec']; rw [List.length_set]; exact h.dec_recv_len,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x hx; rcases List.mem_append.mp hx with hx | hx
    · exact h.reqs_inv x hx
    · rw [List.mem_singleton.mp hx]; exact ⟨Pipeline.inv_initUnregistered cfg.numLayers, rfl⟩
  · intro x hx; rcases List.mem_append.mp hx with hx | hx
    · exact h.uuid_lt x hx
    · rw [List.mem_singleton.mp hx]; exact hult
  · intro x hx hsg; rcases List.mem_append.mp hx with hx | hx
    · exact h.send_unreg x hx hsg
    · rw [List.mem_singleton.mp hx]; exact ⟨rfl, rfl, rfl⟩
  · intro x hx hsg; rcases List.mem_append.mp hx with hx | hx
    · exact h.send_reg x hx hsg
    · rw [List.mem_singleton.mp hx] at hsg; cases hsg
  · intro x hx g hsg hsr; rcases List.mem_append.mp hx with hx | hx
    · exact h.send_seated x hx g hsg hsr
    · rw [List.mem_singleton.mp hx] at hsg; cases hsg
  · intro x hx; rcases List.mem_append.mp hx with hx | hx
    · exact h.send_pub x hx
    · rw [List.mem_singleton.mp hx]; exact ⟨fun _ => rfl, fun hc => by cases hc⟩
  · intro u e hue
    obtain ⟨idx, t, hidx, hu, hsg, hsr⟩ := h.send_table_owned u e hue
    exact ⟨idx, t, by rw [List.getElem?_append_left (lt_length_of_getElem?_eq hidx)]; exact hidx, hu, hsg, hsr⟩
  · intro i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu
    have hlt1 := hlt_of_append h1 fun heq => by rw [heq] at hsg1; cases hsg1
    have hlt2 := hlt_of_append h2 fun heq => by rw [heq] at hsg2; cases hsg2
    rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
    exact h.active_send_unique i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu
  · intro x hx hnr; rcases List.mem_append.mp hx with hx | hx
    · dsimp only [dec']; rw [List.getElem?_set_ne (Ne.symm (hno_unret x hx hnr))]
      exact h.recv_seated x hx hnr
    · rw [List.mem_singleton.mp hx]; dsimp only [dec']
      rw [List.getElem?_set_self (h.dec_recv_len ▸ hult)]; rfl
  · intro x hx; rcases List.mem_append.mp hx with hx | hx
    · exact h.recv_pub x hx
    · rw [List.mem_singleton.mp hx]; exact ⟨fun _ => rfl, fun hc => by cases hc⟩
  · intro x hx hp; rcases List.mem_append.mp hx with hx | hx
    · exact h.done_recving_ok x hx hp
    · rw [List.mem_singleton.mp hx] at hp
      simp [Pipeline.initUnregistered, Pipeline.init, Recv.initLoad] at hp
  · intro u e hue
    by_cases hu : u = uuid
    · subst hu; dsimp only [dec'] at hue
      rw [List.getElem?_set_self (h.dec_recv_len ▸ hult), Option.some.injEq, Option.some.injEq] at hue
      subst hue; exact ⟨st.reqs.length, newT, by simp [newT], rfl, rfl, rfl⟩
    · dsimp only [dec'] at hue; rw [List.getElem?_set_ne (Ne.symm hu)] at hue
      obtain ⟨idx, t, hidx, htu, hgen, htnr⟩ := h.recv_table_owned u e hue
      exact ⟨idx, t, by rw [List.getElem?_append_left (lt_length_of_getElem?_eq hidx)]; exact hidx, htu, hgen, htnr⟩
  · intro r hr
    obtain ⟨idx, t, hidx, hrid, hpub⟩ := h.done_recving_sound r hr
    exact ⟨idx, t, by rw [List.getElem?_append_left (lt_length_of_getElem?_eq hidx)]; exact hidx, hrid, hpub⟩
  · intro x hx hp; rcases List.mem_append.mp hx with hx | hx
    · exact h.done_sending_ok x hx hp
    · rw [List.mem_singleton.mp hx] at hp
      simp [Pipeline.initUnregistered, Pipeline.init, Send.init] at hp
  · intro r hr
    obtain ⟨idx, t, hidx, hrid, hpub⟩ := h.done_sending_sound r hr
    exact ⟨idx, t, by rw [List.getElem?_append_left (lt_length_of_getElem?_eq hidx)]; exact hidx, hrid, hpub⟩
  · intro i j t₁ t₂ h1 h2 hnr1 hnr2 hu
    by_cases hlt1 : i < st.reqs.length <;> by_cases hlt2 : j < st.reqs.length
    · rw [List.getElem?_append_left hlt1] at h1; rw [List.getElem?_append_left hlt2] at h2
      exact h.active_recv_unique i j t₁ t₂ h1 h2 hnr1 hnr2 hu
    · exfalso; rw [List.getElem?_append_left hlt1] at h1
      rw [List.getElem?_append_right (Nat.le_of_not_lt hlt2)] at h2
      cases hd : j - st.reqs.length with
      | zero => rw [hd] at h2; simp only [List.getElem?_cons_zero, Option.some.injEq] at h2
                rw [← h2] at hu; exact hno_unret t₁ (getElem?_mem h1) hnr1 hu
      | succ _ => rw [hd] at h2; cases h2
    · exfalso; rw [List.getElem?_append_right (Nat.le_of_not_lt hlt1)] at h1
      rw [List.getElem?_append_left hlt2] at h2
      cases hd : i - st.reqs.length with
      | zero => rw [hd] at h1; simp only [List.getElem?_cons_zero, Option.some.injEq] at h1
                rw [← h1] at hu; exact hno_unret t₂ (getElem?_mem h2) hnr2 hu.symm
      | succ _ => rw [hd] at h1; cases h1
    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt1)] at h1
      rw [List.getElem?_append_right (Nat.le_of_not_lt hlt2)] at h2
      have h01 : i - st.reqs.length = 0 := by cases hd : i - st.reqs.length <;> simp_all
      have h02 : j - st.reqs.length = 0 := by cases hd : j - st.reqs.length <;> simp_all
      omega

/-! ## Per-event preservation lemmas -/

private theorem step_startRead_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {reqId : UuidTable.ReqId} {uuid : UuidTable.Uuid}
    (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.startRead reqId uuid) = some st') :
    UuidMultiInv cfg st' := by
  dsimp only [UuidMulti.step] at hs
  cases hget : st.decodeTable.recvTable[uuid]? with
  | none => simp only [hget] at hs; cases hs
  | some opt =>
    have hult : uuid < cfg.numUuids := h.dec_recv_len ▸ lt_length_of_getElem?_eq hget
    cases opt with
    | some inc =>
      simp only [hget] at hs
      obtain ⟨dec', hdec, hs'⟩ := Option.map_eq_some_iff.mp hs
      by_cases hlive : inc.recv.life.done = false
      · simp only [hlive, Bool.not_false, ↓reduceIte] at hs'; subst hs'
        dsimp only [UuidTable.step] at hdec
        simp only [hget, hlive, Bool.not_false, ↓reduceIte] at hdec
        split at hdec <;> (injection hdec with h'; subst h')
        · exact h
        · exact inv_with_failedRecving h h.dec_cfg
            ⟨h.dec_inv.slots, h.dec_inv.recv_inv, h.dec_inv.send_inv⟩ rfl rfl rfl
      · have hdone : inc.recv.life.done = true := by cases hb : inc.recv.life.done <;> simp_all
        simp only [hdone, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hs'
        dsimp only [UuidTable.step] at hdec
        simp only [hget, hdone, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hdec
        by_cases hfree : 0 < st.decodeTable.freeSlots
        · simp only [hfree, ↓reduceIte, Option.some.injEq] at hdec hs'; subst hdec hs'
          have hret := inv_retireIncumbent (failedRecving' := (UuidTable.recordRecvReport
            st.decodeTable.doneRecving st.decodeTable.failedRecving inc.reqId inc.recv.life.statusOk).2)
            h hget hdone
          have hnone : (st.decodeTable.recvTable.set uuid none)[uuid]? = some none :=
            List.getElem?_set_self (h.dec_recv_len ▸ hult)
          have hsp := inv_spawnReq hret hnone hfree (reqId := reqId)
          dsimp only at hsp
          rw [set_set_same] at hsp
          simpa [h.cfg_eq, h.dec_cfg] using hsp
        · simp only [hfree, ↓reduceIte, Option.some.injEq] at hdec hs'; subst hdec hs'
          exact inv_retireIncumbent h hget hdone
    | none =>
      simp only [hget] at hs
      obtain ⟨dec', hdec, hs'⟩ := Option.map_eq_some_iff.mp hs
      have hsnd_none : st.decodeTable.sendTable[uuid]? = some none := by
        rw [h.dec_send_empty]; exact replicate_none_getElem?_eq hult
      dsimp only [UuidTable.step] at hdec
      simp only [hget, hsnd_none] at hdec
      by_cases hfree : 0 < st.decodeTable.freeSlots
      · simp only [hfree, ↓reduceIte, Option.some.injEq] at hdec hs'; subst hdec hs'
        simpa [h.cfg_eq, h.dec_cfg] using inv_spawnReq h hget hfree (reqId := reqId)
      · simp only [hfree, ↓reduceIte, Option.some.injEq] at hdec hs'; subst hdec hs'
        have hdec_inv' : UuidTable.Inv { st.decodeTable with
            failedRecving := UuidTable.insertReq st.decodeTable.failedRecving reqId } :=
          ⟨h.dec_inv.slots, h.dec_inv.recv_inv, h.dec_inv.send_inv⟩
        exact inv_with_failedRecving h h.dec_cfg hdec_inv' rfl rfl rfl

private theorem step_notifyForRead_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat}
    (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.notifyForRead idx) = some st') :
    UuidMultiInv cfg st' := by
  dsimp only [UuidMulti.step] at hs
  cases hget : st.reqs[idx]? with
  | none => simp only [hget] at hs; cases hs
  | some t =>
    simp only [hget] at hs
    cases hsg : t.sendGen with
    | some _ => simp only [hsg] at hs; cases hs
    | none =>
      simp only [hsg] at hs
      obtain ⟨pre', hpre, hs'⟩ := Option.bind_eq_some_iff.mp hs
      obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
      subst hs''
      have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hget)
      have hult := h.uuid_lt t (getElem?_mem hget)
      have hsu := h.send_unreg t (getElem?_mem hget) hsg
      have hp_eq : p' = { t.pipe with registered := true } := by
        dsimp only [Pipeline.step, Pipeline.notifyForRead] at hp'
        simp only [hsu.2.1, ↓reduceIte, Option.some.injEq] at hp'; exact hp'.symm
      have hrt_n : st.prefillTable.recvTable[t.uuid]? = some none := by
        rw [h.pre_recv_empty]; exact replicate_none_getElem?_eq hult
      have ⟨hst_n, hpre_tbl⟩ :
          st.prefillTable.sendTable[t.uuid]? = some none ∧
          pre'.sendTable = st.prefillTable.sendTable.set t.uuid
            (some { reqId := t.reqId, gen := st.prefillTable.nextGen, send := Send.init cfg.numLayers }) := by
        dsimp only [UuidTable.step] at hpre
        cases hst_u : st.prefillTable.sendTable[t.uuid]? with
        | none => simp [hst_u, hrt_n] at hpre
        | some opt =>
          cases opt with
          | some _ => simp [hst_u, hrt_n] at hpre
          | none =>
            simp only [hst_u, hrt_n, Option.some.injEq] at hpre
            subst hpre; exact ⟨rfl, by simp [h.pre_cfg]⟩
      have hno_old : ∀ x ∈ st.reqs, x.sendGen.isSome = true → x.sendRetired = false → x.uuid ≠ t.uuid :=
        fun x hx hxg hxr heq => by
          cases hxg' : x.sendGen with
          | none => simp [hxg'] at hxg
          | some g => have hs := h.send_seated x hx g hxg' hxr; rw [heq, hst_n] at hs; cases hs
      have hds_eq := uuidTable_doneSending_eq_of_send_ne_sweep hpre trivial
      let t' : TrackedReq := { t with sendGen := some st.prefillTable.nextGen, pipe := p' }
      exact inv_set_send (t' := t') h hget rfl rfl rfl rfl (by dsimp only [t']; rw [hp_eq])
        ((uuidTable_cfg_eq hpre).trans h.pre_cfg) (UuidTable.step_inv h.pre_inv hpre)
        ((uuidTable_recvTable_eq_of_send hpre trivial).trans h.pre_recv_empty)
        (by rw [hpre_tbl, List.length_set]; exact h.pre_send_len)
        (Pipeline.step_inv hpinv hp') ((Pipeline.step_numLayers hp').trans hpn)
        (fun hc => by cases hc)
        (fun _ => by dsimp only [t']; rw [hp_eq])
        (by dsimp only [t']; rw [hp_eq]; exact h.send_pub t (getElem?_mem hget))
        (fun x hx g hxg hxr => by
          rcases mem_set_cases hx with rfl | hx
          · dsimp only [t'] at hxg ⊢
            simp only [Option.some.injEq] at hxg; subst hxg
            rw [hpre_tbl, List.getElem?_set_self (h.pre_send_len ▸ hult), hp_eq, hsu.2.2]
          · cases hxg' : x.sendGen with
            | none => rw [hxg'] at hxg; cases hxg
            | some _ =>
              rw [hpre_tbl, List.getElem?_set_ne (Ne.symm (hno_old x hx (by simp [hxg']) hxr))]
              exact h.send_seated x hx g hxg hxr)
        (fun u e hue => by
          by_cases hu : u = t.uuid
          · subst hu; rw [hpre_tbl, List.getElem?_set_self (h.pre_send_len ▸ hult),
              Option.some.injEq, Option.some.injEq] at hue; subst hue
            exact ⟨idx, t', List.getElem?_set_self (lt_length_of_getElem?_eq hget), rfl, rfl, hsu.1⟩
          · rw [hpre_tbl, List.getElem?_set_ne (Ne.symm hu)] at hue
            obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.send_table_owned u e hue
            exact set_getElem_lift hget hj
              (fun _ heq => by subst heq; exact absurd hxu.symm hu)
              (fun _ => ⟨hxu, hxg, hxr⟩))
        (fun i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu => by
          have hl : ∀ {k : Nat} {x : TrackedReq}, (st.reqs.set idx t')[k]? = some x →
              x.sendGen.isSome = true → x.sendRetired = false →
              k = idx ∧ x.uuid = t.uuid ∨ st.reqs[k]? = some x := fun {k x} hk hks hkr => by
            by_cases hki : k = idx
            · subst hki; rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hk
              subst hk; exact Or.inl ⟨rfl, rfl⟩
            · rw [List.getElem?_set_ne (Ne.symm hki)] at hk; exact Or.inr hk
          rcases hl h1 hsg1 hsr1 with ⟨rfl, hu1⟩ | h1' <;>
            rcases hl h2 hsg2 hsr2 with ⟨rfl, hu2⟩ | h2'
          · rfl
          · exact absurd (hu.symm.trans hu1) (hno_old t₂ (getElem?_mem h2') hsg2 hsr2)
          · exact absurd (hu.trans hu2) (hno_old t₁ (getElem?_mem h1') hsg1 hsr1)
          · exact h.active_send_unique i j t₁ t₂ h1' h2' hsg1 hsg2 hsr1 hsr2 hu)
        (fun x hx hp => by
          rw [hds_eq]; rcases mem_set_cases hx with rfl | hx
          · dsimp only [t'] at hp ⊢; rw [hp_eq] at hp; exact h.done_sending_ok t (getElem?_mem hget) hp
          · exact h.done_sending_ok x hx hp)
        (fun r hr => by
          rw [hds_eq] at hr
          obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_sending_sound r hr
          exact set_getElem_lift hget hj
            (fun _ heq => by subst heq; exact ⟨hrid_x, by dsimp only [t']; rw [hp_eq]; exact hp⟩)
            (fun _ => ⟨hrid_x, hp⟩))

private theorem step_reqStep_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat} {e : Pipeline.Ev}
    (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.reqStep idx e) = some st') :
    UuidMultiInv cfg st' := by
  obtain ⟨t, p', pre', dec', hget, hp', hneN, hneSP, hneRP, hpre_s, hdec_s, hs'⟩ :=
    reqStep_eq_some_set h hs
  subst hs'
  have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hget)
  have ⟨hreg_eq, hproj⟩ := pipe_step_send_recv_reg hneN hp'
  have hspub_eq := send_published_eq_of_step_ne_publish hneN hneSP hp'
  have hrpub_eq := recv_published_eq_of_step_ne_publish hneN hneRP hp'
  cases hs_ev : UuidMulti.sendEvOf e with
  | some se =>
    have hno_r : UuidMulti.recvEvOf e = none := by
      cases e <;> simp [UuidMulti.sendEvOf] at hs_ev <;> rfl
    rw [hs_ev] at hpre_s; rw [hno_r] at hdec_s; subst hdec_s
    have hr_eq : p'.recv = t.pipe.recv := by
      cases e <;> simp only [UuidMulti.sendEvOf] at hs_ev <;> (try cases hs_ev) <;> exact hproj.2
    have hss_eq : Send.step t.pipe.send se = some p'.send := by
      cases e <;> simp only [UuidMulti.sendEvOf, Option.some.injEq] at hs_ev <;>
        (try cases hs_ev) <;> exact hproj.1
    cases hsg : t.sendGen with
    | none => rw [hsg] at hpre_s; simp at hpre_s
    | some g =>
      have hseat := h.send_seated t (getElem?_mem hget) g hsg hpre_s.2.1
      have hpre_tbl : pre'.sendTable = st.prefillTable.sendTable.set t.uuid
          (some { reqId := t.reqId, gen := g, send := p'.send }) := by
        have hstep := hpre_s.2.2; dsimp only [UuidTable.step] at hstep
        simp only [hseat, hss_eq, Option.some.injEq] at hstep; subst hstep; rfl
      have hds_eq := uuidTable_doneSending_eq_of_send_ne_sweep hpre_s.2.2 trivial
      let t' : TrackedReq := { t with pipe := p' }
      rw [← hsg]
      exact inv_set_send (t' := t') h hget rfl rfl rfl rfl hr_eq
        ((uuidTable_cfg_eq hpre_s.2.2).trans h.pre_cfg) (UuidTable.step_inv h.pre_inv hpre_s.2.2)
        ((uuidTable_recvTable_eq_of_send hpre_s.2.2 trivial).trans h.pre_recv_empty)
        ((uuidTable_sendTable_len_of_sendStep hpre_s.2.2).trans h.pre_send_len)
        (Pipeline.step_inv hpinv hp') ((Pipeline.step_numLayers hp').trans hpn)
        (fun hc => by dsimp only [t'] at hc; rw [hsg] at hc; cases hc)
        (fun hxg => hreg_eq.trans (h.send_reg t (getElem?_mem hget) hxg))
        ⟨fun _ => by dsimp only [t']; rw [hspub_eq]; exact (h.send_pub t (getElem?_mem hget)).1 hpre_s.2.1,
         fun hc => by dsimp only [t'] at hc; rw [hpre_s.2.1] at hc; cases hc⟩
        (fun x hx gx hxg hxr => by
          obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hx
          by_cases hji : j = idx
          · subst hji; rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hj
            subst hj; dsimp only [t'] at hxg ⊢; rw [hsg, Option.some.injEq] at hxg; subst hxg
            rw [hpre_tbl, List.getElem?_set_self (h.pre_send_len ▸ h.uuid_lt t (getElem?_mem hget))]
          · rw [List.getElem?_set_ne (Ne.symm hji)] at hj
            have hne_u : x.uuid ≠ t.uuid := fun heq =>
              hji (h.active_send_unique j idx x t hj hget (by simp [hxg]) hpre_s.1 hxr hpre_s.2.1 heq)
            rw [hpre_tbl, List.getElem?_set_ne (Ne.symm hne_u)]
            exact h.send_seated x (getElem?_mem hj) gx hxg hxr)
        (fun u e hue => by
          by_cases hu : u = t.uuid
          · subst hu
            rw [hpre_tbl, List.getElem?_set_self (h.pre_send_len ▸ h.uuid_lt t (getElem?_mem hget)),
              Option.some.injEq, Option.some.injEq] at hue; subst hue
            exact ⟨idx, t', List.getElem?_set_self (lt_length_of_getElem?_eq hget), rfl, hsg, hpre_s.2.1⟩
          · rw [hpre_tbl, List.getElem?_set_ne (Ne.symm hu)] at hue
            obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.send_table_owned u e hue
            exact set_getElem_lift hget hj
              (fun _ heq => by subst heq; exact absurd hxu.symm hu)
              (fun _ => ⟨hxu, hxg, hxr⟩))
        (fun i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu =>
          unique_set_pres (t' := t') (pred := fun x => x.sendGen.isSome && !x.sendRetired) hget rfl (fun p => p)
            (fun i j a b h1 h2 hp1 hp2 hu => by
              simp only [Bool.and_eq_true, Bool.not_eq_true'] at hp1 hp2
              exact h.active_send_unique i j a b h1 h2 hp1.1 hp2.1 hp1.2 hp2.2 hu)
            i j t₁ t₂ h1 h2 (by simp [hsg1, hsr1]) (by simp [hsg2, hsr2]) hu)
        (fun x hx hp => by
          rw [hds_eq]; rcases mem_set_cases hx with rfl | hx
          · exact h.done_sending_ok t (getElem?_mem hget) (hspub_eq ▸ hp)
          · exact h.done_sending_ok x hx hp)
        (fun r hr => by
          rw [hds_eq] at hr
          obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_sending_sound r hr
          exact set_getElem_lift hget hj
            (fun _ heq => by subst heq; exact ⟨hrid_x, by dsimp only [t']; rw [hspub_eq, hp]⟩)
            (fun _ => ⟨hrid_x, hp⟩))
  | none =>
    rw [hs_ev] at hpre_s; subst hpre_s
    have hs_eq : p'.send = t.pipe.send := by
      cases e <;> (first | exact absurd rfl hneN | (simp [UuidMulti.sendEvOf] at hs_ev; done) | exact hproj.1 | exact hproj.2)
    cases hr_ev : UuidMulti.recvEvOf e with
    | none =>
      rw [hr_ev] at hdec_s; subst hdec_s
      have hr_eq : p'.recv = t.pipe.recv := by
        cases e <;> (first | exact absurd rfl hneN | (simp [UuidMulti.recvEvOf] at hr_ev; done) | exact hproj.2)
      exact inv_set_pipe h hget (Pipeline.step_inv hpinv hp') ((Pipeline.step_numLayers hp').trans hpn)
        hs_eq hr_eq hreg_eq
    | some re =>
      rw [hr_ev] at hdec_s
      have hrr_eq : Recv.step t.pipe.recv re = some p'.recv := by
        cases e <;> simp only [UuidMulti.recvEvOf, Option.some.injEq] at hr_ev <;>
          (try cases hr_ev) <;> exact hproj.1
      have hseat := h.recv_seated t (getElem?_mem hget) hdec_s.1
      have hdec_tbl : dec'.recvTable = st.decodeTable.recvTable.set t.uuid
          (some { reqId := t.reqId, gen := t.recvGen, recv := p'.recv }) := by
        have hstep := hdec_s.2; dsimp only [UuidTable.step] at hstep
        simp only [hseat, hrr_eq, Option.some.injEq] at hstep; subst hstep; rfl
      have hdr_eq := uuidTable_doneRecving_eq_of_recvStep hdec_s.2
      let t' : TrackedReq := { t with pipe := p' }
      exact inv_set_recv (t' := t') h hget rfl rfl rfl rfl hreg_eq hs_eq
        ((uuidTable_cfg_eq hdec_s.2).trans h.dec_cfg) (UuidTable.step_inv h.dec_inv hdec_s.2)
        ((uuidTable_sendTable_eq_of_recv hdec_s.2 trivial).trans h.dec_send_empty)
        ((uuidTable_recvTable_len_of_recvStep hdec_s.2).trans h.dec_recv_len)
        (Pipeline.step_inv hpinv hp') ((Pipeline.step_numLayers hp').trans hpn)
        (fun x hx hnrx => by
          obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hx
          by_cases hji : j = idx
          · subst hji; rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hj
            subst hj; dsimp only [t']
            rw [hdec_tbl, List.getElem?_set_self (h.dec_recv_len ▸ h.uuid_lt t (getElem?_mem hget))]
          · rw [List.getElem?_set_ne (Ne.symm hji)] at hj
            have hne_u : x.uuid ≠ t.uuid := fun heq =>
              hji (h.active_recv_unique j idx x t hj hget hnrx hdec_s.1 heq)
            rw [hdec_tbl, List.getElem?_set_ne (Ne.symm hne_u)]
            exact h.recv_seated x (getElem?_mem hj) hnrx)
        ⟨fun _ => by dsimp only [t']; rw [hrpub_eq]; exact (h.recv_pub t (getElem?_mem hget)).1 hdec_s.1,
         fun hc => by dsimp only [t'] at hc; rw [hdec_s.1] at hc; cases hc⟩
        (fun u e hue => by
          by_cases hu : u = t.uuid
          · subst hu
            rw [hdec_tbl, List.getElem?_set_self (h.dec_recv_len ▸ h.uuid_lt t (getElem?_mem hget)),
              Option.some.injEq, Option.some.injEq] at hue; subst hue
            exact ⟨idx, t', List.getElem?_set_self (lt_length_of_getElem?_eq hget), rfl, rfl, hdec_s.1⟩
          · rw [hdec_tbl, List.getElem?_set_ne (Ne.symm hu)] at hue
            obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.recv_table_owned u e hue
            exact set_getElem_lift hget hj
              (fun _ heq => by subst heq; exact absurd hxu.symm hu)
              (fun _ => ⟨hxu, hxg, hxr⟩))
        (fun i j t₁ t₂ h1 h2 hnr1 hnr2 hu =>
          unique_set_pres (t' := t') (pred := fun x => !x.recvRetired) hget rfl (fun p => p)
            (fun i j a b h1 h2 hp1 hp2 hu => by
              simp only [Bool.not_eq_true'] at hp1 hp2
              exact h.active_recv_unique i j a b h1 h2 hp1 hp2 hu)
            i j t₁ t₂ h1 h2 (by simp [hnr1]) (by simp [hnr2]) hu)
        (fun x hx hp => by
          rw [hdr_eq]; rcases mem_set_cases hx with rfl | hx
          · exact h.done_recving_ok t (getElem?_mem hget) (hrpub_eq ▸ hp)
          · exact h.done_recving_ok x hx hp)
        (fun r hr => by
          rw [hdr_eq] at hr
          obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_recving_sound r hr
          exact set_getElem_lift hget hj
            (fun _ heq => by subst heq; exact ⟨hrid_x, by dsimp only [t']; rw [hrpub_eq, hp]⟩)
            (fun _ => ⟨hrid_x, hp⟩))

private theorem step_sweepSend_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat}
    (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.sweepSend idx) = some st') :
    UuidMultiInv cfg st' := by
  dsimp only [UuidMulti.step] at hs
  cases hget : st.reqs[idx]? with
  | none => simp only [hget] at hs; cases hs
  | some t =>
    simp only [hget] at hs
    split at hs
    · rename_i hsg_sr
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hsg_sr
      obtain ⟨pre', hpre, hs'⟩ := Option.bind_eq_some_iff.mp hs
      obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
      subst hs''
      cases hsg : t.sendGen with
      | none => simp [hsg] at hsg_sr
      | some gt =>
        have hseat := h.send_seated t (getElem?_mem hget) gt hsg hsg_sr.2
        have ⟨hdone, hpre_tbl, hpre_done⟩ :
            t.pipe.send.life.done = true ∧
            pre'.sendTable = st.prefillTable.sendTable.set t.uuid none ∧
            pre'.doneSending = (UuidTable.recordSendReport st.prefillTable.doneSending
              st.prefillTable.failedRecving t.reqId t.pipe.send.life.statusOk).1 := by
          dsimp only [UuidTable.step] at hpre; simp only [hseat] at hpre
          split at hpre
          · injection hpre with h'; subst h'; exact ⟨by assumption, rfl, rfl⟩
          · cases hpre
        have hpubn := (h.send_pub t (getElem?_mem hget)).1 hsg_sr.2
        have hp_eq : p' = { t.pipe with send := { t.pipe.send with published := some t.pipe.send.life.statusOk } } := by
          simp [Pipeline.step, Pipeline.sendStep, Send.step, Send.publish, hdone, hpubn] at hp'
          exact hp'.symm
        have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hget)
        let t' : TrackedReq := { t with pipe := p', sendRetired := true }
        rw [← hsg]
        exact inv_set_send (t' := t') h hget rfl rfl rfl rfl (by dsimp only [t']; rw [hp_eq])
          ((uuidTable_cfg_eq hpre).trans h.pre_cfg) (UuidTable.step_inv h.pre_inv hpre)
          ((uuidTable_recvTable_eq_of_send hpre trivial).trans h.pre_recv_empty)
          (by rw [hpre_tbl, List.length_set]; exact h.pre_send_len)
          (Pipeline.step_inv hpinv hp') ((Pipeline.step_numLayers hp').trans hpn)
          (fun hc => by dsimp only [t'] at hc; rw [hsg] at hc; cases hc)
          (fun _ => by dsimp only [t']; rw [hp_eq]; exact h.send_reg t (getElem?_mem hget) hsg_sr.1)
          ⟨fun hc => (by cases hc), fun _ => (by dsimp only [t']; rw [hp_eq]; exact ⟨hdone, by simp⟩)⟩
          (fun x hx g hxg hxr => by
            obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hx
            by_cases hji : j = idx
            · subst hji; rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hj
              subst hj; cases hxr
            · rw [List.getElem?_set_ne (Ne.symm hji)] at hj
              have hne_u : x.uuid ≠ t.uuid := fun heq =>
                hji (h.active_send_unique j idx x t hj hget (by simp [hxg]) hsg_sr.1 hxr hsg_sr.2 heq)
              rw [hpre_tbl, List.getElem?_set_ne (Ne.symm hne_u)]
              exact h.send_seated x (getElem?_mem hj) g hxg hxr)
          (fun u e hue => by
            by_cases hu : u = t.uuid
            · subst hu; rw [hpre_tbl, List.getElem?_set_self (h.pre_send_len ▸ h.uuid_lt t (getElem?_mem hget))] at hue
              cases hue
            · rw [hpre_tbl, List.getElem?_set_ne (Ne.symm hu)] at hue
              obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.send_table_owned u e hue
              exact set_getElem_lift hget hj
                (fun _ heq => by subst heq; exact absurd hxu.symm hu)
                (fun _ => ⟨hxu, hxg, hxr⟩))
          (fun i j t₁ t₂ h1 h2 hsg1 hsg2 hsr1 hsr2 hu =>
            unique_set_pres (t' := t') (pred := fun x => x.sendGen.isSome && !x.sendRetired) hget rfl
              (fun hc => by simp [t'] at hc)
              (fun i j a b h1 h2 hp1 hp2 hu => by
                simp only [Bool.and_eq_true, Bool.not_eq_true'] at hp1 hp2
                exact h.active_send_unique i j a b h1 h2 hp1.1 hp2.1 hp1.2 hp2.2 hu)
              i j t₁ t₂ h1 h2 (by simp [hsg1, hsr1]) (by simp [hsg2, hsr2]) hu)
          (fun x hx hp => by
            rw [hpre_done]; rcases mem_set_cases hx with rfl | hx
            · dsimp only [t'] at hp ⊢; rw [hp_eq, Option.some.injEq] at hp; rw [hp]
              exact recordSendReport_done_self
            · exact recordSendReport_done_mono (h.done_sending_ok x hx hp))
          (fun r hr => by
            rw [hpre_done] at hr
            rcases recordSendReport_done_mem hr with hr_old | ⟨hok, rfl⟩
            · obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_sending_sound r hr_old
              exact set_getElem_lift hget hj
                (fun _ heq => by subst heq; rw [hpubn] at hp; cases hp)
                (fun _ => ⟨hrid_x, hp⟩)
            · exact ⟨idx, t', List.getElem?_set_self (lt_length_of_getElem?_eq hget), rfl,
                by dsimp only [t']; rw [hp_eq, hok]⟩)
    · cases hs

private theorem step_sweepRecv_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat}
    (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.sweepRecv idx) = some st') :
    UuidMultiInv cfg st' := by
  dsimp only [UuidMulti.step] at hs
  cases hget : st.reqs[idx]? with
  | none => simp only [hget] at hs; cases hs
  | some t =>
    simp only [hget] at hs
    split at hs
    · rename_i hnr
      simp only [Bool.not_eq_true'] at hnr
      obtain ⟨dec', hdec, hs'⟩ := Option.bind_eq_some_iff.mp hs
      obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
      subst hs''
      have hseat := h.recv_seated t (getElem?_mem hget) hnr
      have ⟨hdone, hdec_tbl, hdec_done⟩ :
          t.pipe.recv.life.done = true ∧
          dec'.recvTable = st.decodeTable.recvTable.set t.uuid none ∧
          dec'.doneRecving = (UuidTable.recordRecvReport st.decodeTable.doneRecving
            st.decodeTable.failedRecving t.reqId t.pipe.recv.life.statusOk).1 := by
        dsimp only [UuidTable.step] at hdec; simp only [hseat] at hdec
        split at hdec
        · injection hdec with h'; subst h'; exact ⟨by assumption, rfl, rfl⟩
        · cases hdec
      have hpubn := (h.recv_pub t (getElem?_mem hget)).1 hnr
      have hp_eq : p' = { t.pipe with recv := { t.pipe.recv with published := some t.pipe.recv.life.statusOk } } := by
        simp [Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish, hdone, hpubn] at hp'
        exact hp'.symm
      have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hget)
      let t' : TrackedReq := { t with pipe := p', recvRetired := true }
      exact inv_set_recv (t' := t') h hget rfl rfl rfl rfl (by dsimp only [t']; rw [hp_eq]) (by dsimp only [t']; rw [hp_eq])
        ((uuidTable_cfg_eq hdec).trans h.dec_cfg) (UuidTable.step_inv h.dec_inv hdec)
        ((uuidTable_sendTable_eq_of_recv hdec trivial).trans h.dec_send_empty)
        (by rw [hdec_tbl, List.length_set]; exact h.dec_recv_len)
        (Pipeline.step_inv hpinv hp') ((Pipeline.step_numLayers hp').trans hpn)
        (fun x hx hnrx => by
          obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hx
          by_cases hji : j = idx
          · subst hji; rw [List.getElem?_set_self (lt_length_of_getElem?_eq hget), Option.some.injEq] at hj
            subst hj; cases hnrx
          · rw [List.getElem?_set_ne (Ne.symm hji)] at hj
            have hne_u : x.uuid ≠ t.uuid := fun heq =>
              hji (h.active_recv_unique j idx x t hj hget hnrx hnr heq)
            rw [hdec_tbl, List.getElem?_set_ne (Ne.symm hne_u)]
            exact h.recv_seated x (getElem?_mem hj) hnrx)
        ⟨fun hc => (by cases hc), fun _ => (by dsimp only [t']; rw [hp_eq]; exact ⟨hdone, by simp⟩)⟩
        (fun u e hue => by
          by_cases hu : u = t.uuid
          · subst hu; rw [hdec_tbl, List.getElem?_set_self (h.dec_recv_len ▸ h.uuid_lt t (getElem?_mem hget))] at hue
            cases hue
          · rw [hdec_tbl, List.getElem?_set_ne (Ne.symm hu)] at hue
            obtain ⟨j, x, hj, hxu, hxg, hxr⟩ := h.recv_table_owned u e hue
            exact set_getElem_lift hget hj
              (fun _ heq => by subst heq; exact absurd hxu.symm hu)
              (fun _ => ⟨hxu, hxg, hxr⟩))
        (fun i j t₁ t₂ h1 h2 hnr1 hnr2 hu =>
          unique_set_pres (t' := t') (pred := fun x => !x.recvRetired) hget rfl
            (fun hc => by simp [t'] at hc)
            (fun i j a b h1 h2 hp1 hp2 hu => by
              simp only [Bool.not_eq_true'] at hp1 hp2
              exact h.active_recv_unique i j a b h1 h2 hp1 hp2 hu)
            i j t₁ t₂ h1 h2 (by simp [hnr1]) (by simp [hnr2]) hu)
        (fun x hx hp => by
          rw [hdec_done]; rcases mem_set_cases hx with rfl | hx
          · dsimp only [t'] at hp ⊢; rw [hp_eq, Option.some.injEq] at hp; rw [hp]
            exact recordRecvReport_done_self
          · exact recordRecvReport_done_mono (h.done_recving_ok x hx hp))
        (fun r hr => by
          rw [hdec_done] at hr
          rcases recordRecvReport_done_mem hr with hr_old | ⟨hok, rfl⟩
          · obtain ⟨j, x, hj, hrid_x, hp⟩ := h.done_recving_sound r hr_old
            exact set_getElem_lift hget hj
              (fun _ heq => by subst heq; rw [hpubn] at hp; cases hp)
              (fun _ => ⟨hrid_x, hp⟩)
          · exact ⟨idx, t', List.getElem?_set_self (lt_length_of_getElem?_eq hget), rfl,
              by dsimp only [t']; rw [hp_eq, hok]⟩)
    · cases hs

private theorem step_recyclePrefill_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat} (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.recyclePrefill idx) = some st') :
    UuidMultiInv cfg st' := by
  dsimp only [UuidMulti.step] at hs
  cases hget : st.reqs[idx]? with
  | none => simp only [hget] at hs; cases hs
  | some t =>
    simp only [hget] at hs; split at hs
    · rename_i hcond; simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
      injection hs with hs'; subst hs'
      have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hget)
      exact inv_set_pipe h hget (hpinv.recyclePrefillBufs hcond.1) hpn rfl rfl rfl
    · cases hs

private theorem step_recycleAll_inv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat} (h : UuidMultiInv cfg st) (hs : UuidMulti.step st (.recycleAll idx) = some st') :
    UuidMultiInv cfg st' := by
  dsimp only [UuidMulti.step] at hs
  cases hget : st.reqs[idx]? with
  | none => simp only [hget] at hs; cases hs
  | some t =>
    simp only [hget] at hs; split at hs
    · rename_i hcond; simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
      injection hs with hs'; subst hs'
      have ⟨hpinv, hpn⟩ := h.reqs_inv t (getElem?_mem hget)
      exact inv_set_pipe h hget (hpinv.recycleAllBufs hcond.1.1) hpn rfl rfl rfl
    · cases hs

theorem step_uuidMultiInv {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {ev : UuidMultiEv} (h : UuidMultiInv cfg st) (hs : UuidMulti.step st ev = some st') :
    UuidMultiInv cfg st' := by
  cases ev with
  | startRead _ _ => exact step_startRead_inv h hs
  | notifyForRead _ => exact step_notifyForRead_inv h hs
  | reqStep _ _ => exact step_reqStep_inv h hs
  | sweepSend _ => exact step_sweepSend_inv h hs
  | sweepRecv _ => exact step_sweepRecv_inv h hs
  | recyclePrefill _ => exact step_recyclePrefill_inv h hs
  | recycleAll _ => exact step_recycleAll_inv h hs

theorem reachable_uuidMultiInv {cfg : UuidTable.Config} {st : UuidMultiState}
    (hr : (UuidMulti.sys cfg).Reachable st) : UuidMultiInv cfg st :=
  (UuidMulti.sys cfg).reachable_induction
    (init_uuidMultiInv cfg) (fun _ _ _ hi hs => step_uuidMultiInv hi hs) hr

end TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

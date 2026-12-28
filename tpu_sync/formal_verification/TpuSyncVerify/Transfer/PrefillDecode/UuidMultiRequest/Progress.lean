import TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest.Invariant

/-! # `UuidMultiRequest.Progress`: headline safety, soundness, and progress theorems

Part of `TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest`; the module
docstring and source map live in `UuidMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

open TpuSyncVerify
open TpuSyncVerify.Transfer.PrefillDecode

/-! ## Per-request frame characterization -/

/-- Every enabled `UuidMulti` step preserves the identity `(reqId, uuid, recvGen)`
of an existing request `idx` and takes one of six local shapes on `reqs[idx]`. -/
private theorem step_req_at {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {ev : UuidMultiEv} {idx : Nat} {t : TrackedReq}
    (hinv : UuidMultiInv cfg st) (hget : st.reqs[idx]? = some t)
    (hs : UuidMulti.step st ev = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.reqId = t.reqId ∧ t'.uuid = t.uuid ∧ t'.recvGen = t.recvGen ∧
      (t' = t ∨
       (t.sendGen = none ∧ t'.sendRetired = t.sendRetired ∧ t'.recvRetired = t.recvRetired ∧
         Pipeline.step t.pipe .notifyForRead = some t'.pipe) ∨
       (t'.sendGen = t.sendGen ∧ t'.sendRetired = t.sendRetired ∧ t'.recvRetired = t.recvRetired ∧
         ∃ e, Pipeline.step t.pipe e = some t'.pipe) ∨
       (t.pipe.send.life.done = true ∧ t'.sendGen = t.sendGen ∧ t'.sendRetired = true ∧
         t'.recvRetired = t.recvRetired ∧ Pipeline.step t.pipe (.send .publish) = some t'.pipe) ∨
       (t.pipe.recv.life.done = true ∧ t'.sendGen = t.sendGen ∧ t'.sendRetired = t.sendRetired ∧
         t'.recvRetired = true ∧ Pipeline.step t.pipe (.recv .publish) = some t'.pipe) ∨
       (t'.sendGen = t.sendGen ∧ t'.sendRetired = t.sendRetired ∧ t'.recvRetired = t.recvRetired ∧
         t'.pipe.decodeHbm = t.pipe.decodeHbm ∧ t'.pipe.recv.published = t.pipe.recv.published)) := by
  have hlt := lt_length_of_getElem?_eq hget
  cases ev with
  | startRead _ uuid =>
    dsimp only [UuidMulti.step] at hs
    cases hg : st.decodeTable.recvTable[uuid]? with
    | none => simp only [hg] at hs; cases hs
    | some opt =>
      cases opt with
      | some inc =>
        simp only [hg] at hs
        obtain ⟨_, _, hs'⟩ := Option.map_eq_some_iff.mp hs
        by_cases hlive : inc.recv.life.done = false
        · simp only [hlive, Bool.not_false, ↓reduceIte] at hs'; subst hs'
          exact ⟨t, hget, rfl, rfl, rfl, Or.inl rfl⟩
        · have hdone : inc.recv.life.done = true := by cases hb : inc.recv.life.done <;> simp_all
          have hspec := retireMatchingRecv_spec hinv hg hdone
          have hlt1 : idx < (UuidMulti.retireMatchingRecv uuid st.reqs).length := hspec.1.symm ▸ hlt
          have hgk : (UuidMulti.retireMatchingRecv uuid st.reqs)[idx]? =
              some (UuidMulti.retireMatchingRecv uuid st.reqs)[idx] := List.getElem?_eq_getElem hlt1
          have hsp := hspec.2 idx; simp only [hgk, hget] at hsp
          have hlast := hsp.2.2.2.2.2.2.2
          have hget' : st'.reqs[idx]? = some (UuidMulti.retireMatchingRecv uuid st.reqs)[idx] := by
            simp only [hdone, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hs'
            split at hs' <;> subst hs'
            · rw [List.getElem?_append_left hlt1, hgk]
            · exact hgk
          by_cases hc : t.uuid = uuid ∧ t.recvRetired = false
          · simp only [hc, and_self, ↓reduceIte] at hlast
            have hpubn := (hinv.recv_pub t (getElem?_mem hget)).1 hc.2
            have htdone : t.pipe.recv.life.done = true := by
              have hseat := hinv.recv_seated t (getElem?_mem hget) hc.2
              rw [hc.1, hg, Option.some.injEq, Option.some.injEq] at hseat
              have := congrArg UuidTable.RecvEntry.recv hseat
              dsimp only at this; rw [← this]; exact hdone
            have hp : Pipeline.step t.pipe (.recv .publish) =
                some (UuidMulti.retireMatchingRecv uuid st.reqs)[idx].pipe := by
              have hstep : Pipeline.step t.pipe (.recv .publish) =
                  some { t.pipe with recv := { t.pipe.recv with published := some t.pipe.recv.life.statusOk } } := by
                simp [Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish, htdone, hpubn]
              have hret_eq : (UuidMulti.retireMatchingRecv uuid st.reqs)[idx] =
                  { t with pipe := { t.pipe with recv := { t.pipe.recv with published := some t.pipe.recv.life.statusOk } },
                           recvRetired := true } := by
                have : (UuidMulti.retireMatchingRecv uuid st.reqs)[idx]? =
                    some { t with pipe := { t.pipe with recv := { t.pipe.recv with published := some t.pipe.recv.life.statusOk } },
                                  recvRetired := true } := by
                  simp [UuidMulti.retireMatchingRecv, List.getElem?_map, hget, hc.1, hc.2, hstep]
                rw [hgk, Option.some.injEq] at this; exact this
              rw [hret_eq]; exact hstep
            exact ⟨_, hget', hsp.1, hsp.2.1, hsp.2.2.2.2.1,
              Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨htdone, hsp.2.2.1, hsp.2.2.2.1, hlast.1, hp⟩))))⟩
          · simp only [hc, ↓reduceIte] at hlast
            exact ⟨t, hlast ▸ hget', rfl, rfl, rfl, Or.inl rfl⟩
      | none =>
        simp only [hg] at hs
        obtain ⟨_, _, hs'⟩ := Option.map_eq_some_iff.mp hs
        split at hs' <;> subst hs'
        · exact ⟨t, by rw [List.getElem?_append_left hlt]; exact hget, rfl, rfl, rfl, Or.inl rfl⟩
        · exact ⟨t, hget, rfl, rfl, rfl, Or.inl rfl⟩
  | notifyForRead j =>
    dsimp only [UuidMulti.step] at hs
    cases hg : st.reqs[j]? with
    | none => simp only [hg] at hs; cases hs
    | some tj =>
      simp only [hg] at hs
      cases hsg : tj.sendGen with
      | some _ => simp only [hsg] at hs; cases hs
      | none =>
        simp only [hsg] at hs
        obtain ⟨_, _, hs'⟩ := Option.bind_eq_some_iff.mp hs
        obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
        subst hs''
        by_cases hji : j = idx
        · subst hji; rw [hget, Option.some.injEq] at hg; subst hg
          exact ⟨_, List.getElem?_set_self hlt, rfl, rfl, rfl, Or.inr (Or.inl ⟨hsg, rfl, rfl, hp'⟩)⟩
        · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, rfl, rfl, Or.inl rfl⟩
  | reqStep j e =>
    obtain ⟨tj, pj', _, _, hg, hpj', _, _, _, _, _, hs'⟩ := reqStep_eq_some_set hinv hs
    subst hs'
    by_cases hji : j = idx
    · subst hji; rw [hget, Option.some.injEq] at hg; subst hg
      exact ⟨_, List.getElem?_set_self hlt, rfl, rfl, rfl, Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, e, hpj'⟩))⟩
    · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, rfl, rfl, Or.inl rfl⟩
  | sweepSend j =>
    dsimp only [UuidMulti.step] at hs
    cases hg : st.reqs[j]? with
    | none => simp only [hg] at hs; cases hs
    | some tj =>
      simp only [hg] at hs
      split at hs
      · obtain ⟨_, _, hs'⟩ := Option.bind_eq_some_iff.mp hs
        obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
        subst hs''
        by_cases hji : j = idx
        · subst hji; rw [hget, Option.some.injEq] at hg; subst hg
          have hdone : t.pipe.send.life.done = true := by
            simp only [Pipeline.step, Pipeline.sendStep, Send.step, Send.publish] at hp'
            split at hp'
            · exact (by assumption : _ ∧ _).1
            · cases hp'
          exact ⟨_, List.getElem?_set_self hlt, rfl, rfl, rfl,
            Or.inr (Or.inr (Or.inr (Or.inl ⟨hdone, rfl, rfl, rfl, hp'⟩)))⟩
        · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, rfl, rfl, Or.inl rfl⟩
      · cases hs
  | sweepRecv j =>
    dsimp only [UuidMulti.step] at hs
    cases hg : st.reqs[j]? with
    | none => simp only [hg] at hs; cases hs
    | some tj =>
      simp only [hg] at hs
      split at hs
      · obtain ⟨_, _, hs'⟩ := Option.bind_eq_some_iff.mp hs
        obtain ⟨p', hp', hs''⟩ := Option.map_eq_some_iff.mp hs'
        subst hs''
        by_cases hji : j = idx
        · subst hji; rw [hget, Option.some.injEq] at hg; subst hg
          have hdone : t.pipe.recv.life.done = true := by
            simp only [Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish] at hp'
            split at hp'
            · exact (by assumption : _ ∧ _).1
            · cases hp'
          exact ⟨_, List.getElem?_set_self hlt, rfl, rfl, rfl,
            Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨hdone, rfl, rfl, rfl, hp'⟩))))⟩
        · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, rfl, rfl, Or.inl rfl⟩
      · cases hs
  | recyclePrefill j | recycleAll j =>
    dsimp only [UuidMulti.step] at hs
    cases hg : st.reqs[j]? with
    | none => simp only [hg] at hs; cases hs
    | some tj =>
      simp only [hg] at hs
      split at hs
      · injection hs with hs'; subst hs'
        by_cases hji : j = idx
        · subst hji; rw [hget, Option.some.injEq] at hg; subst hg
          exact ⟨_, List.getElem?_set_self hlt, rfl, rfl, rfl,
            Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, rfl, rfl⟩))))⟩
        · exact ⟨t, by rw [List.getElem?_set_ne hji, hget], rfl, rfl, rfl, Or.inl rfl⟩
      · cases hs

/-! ## Headline theorems -/

/-- **Staging slot conservation & UUID table safety:** across all concurrent
and reused requests, `decodeTable` conserves `StagingBlockAllocator` slots and
both UUID tables preserve `UuidTable.Inv`. -/
theorem uuidMulti_slot_conservation {cfg : UuidTable.Config} {st : UuidMultiState}
    (hr : (UuidMulti.sys cfg).Reachable st) :
    st.decodeTable.freeSlots + UuidTable.activeStaging st.decodeTable.recvTable = cfg.numSlots ∧
    UuidTable.Inv st.prefillTable ∧ UuidTable.Inv st.decodeTable := by
  have hinv := reachable_uuidMultiInv hr
  exact ⟨hinv.dec_cfg ▸ hinv.dec_inv.slots, hinv.pre_inv, hinv.dec_inv⟩

/-- **Handshake safety:** every tracked request satisfies `Pipeline.HandshakeSafe`,
and any request whose send offer has not yet been registered in `prefillTable`
has `registered = false` and `send.pullStarted = false`. -/
theorem uuidMulti_handshake_safe {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t) :
    Pipeline.HandshakeSafe t.pipe ∧
    (t.sendGen = none → t.pipe.registered = false ∧ t.pipe.send.pullStarted = false) := by
  have hinv := reachable_uuidMultiInv hr
  have ⟨hpinv, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
  have hhs := (Pipeline.inv_safe hpinv).2.2.2.2.1
  refine ⟨hhs, fun hsg => ?_⟩
  have hsu := hinv.send_unreg t (getElem?_mem hget) hsg
  exact ⟨hsu.2.1, by simp [hsu.2.2, Send.init]⟩

/-- **Consumer drain-before-reuse:** while a request's receive session is
unsettled (`done = false`), every enabled `UuidMulti` step preserves its
ownership of `uuid` and `(reqId, recvGen)` in `decodeTable.recvTable`. -/
theorem uuidMulti_active_recv_preserved {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {ev : UuidMultiEv} {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hnd : t.pipe.recv.life.done = false)
    (hs : UuidMulti.step st ev = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.recvRetired = false ∧
      st'.decodeTable.recvTable[t.uuid]? =
        some (some { reqId := t.reqId, gen := t.recvGen, recv := t'.pipe.recv }) := by
  have hinv := reachable_uuidMultiInv hr
  have hinv' := step_uuidMultiInv hinv hs
  have hnr : t.recvRetired = false := by
    cases hret : t.recvRetired
    · rfl
    · have hd := ((hinv.recv_pub t (getElem?_mem hget)).2 hret).1; rw [hd] at hnd; cases hnd
  obtain ⟨t', hget', hrid, hu, hgen, hcases⟩ := step_req_at hinv hget hs
  have hnr' : t'.recvRetired = false := by
    rcases hcases with rfl | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨hd, _⟩ | ⟨_, _, h, _⟩
    · exact hnr
    · exact h.trans hnr
    · exact h.trans hnr
    · exact h.trans hnr
    · rw [hd] at hnd; cases hnd
    · exact h.trans hnr
  have hseat' := hinv'.recv_seated t' (getElem?_mem hget') hnr'
  rw [hrid, hu, hgen] at hseat'
  exact ⟨t', hget', hnr', hseat'⟩

/-- **Producer drain-before-reuse:** while a registered send offer is unsettled
(`done = false`), every enabled `UuidMulti` step preserves its ownership of
`uuid` and `(reqId, g)` in `prefillTable.sendTable`. -/
theorem uuidMulti_active_send_preserved {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {ev : UuidMultiEv} {idx g : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hsg : t.sendGen = some g)
    (hnd : t.pipe.send.life.done = false)
    (hs : UuidMulti.step st ev = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.sendGen = some g ∧ t'.sendRetired = false ∧
      st'.prefillTable.sendTable[t.uuid]? =
        some (some { reqId := t.reqId, gen := g, send := t'.pipe.send }) := by
  have hinv := reachable_uuidMultiInv hr
  have hinv' := step_uuidMultiInv hinv hs
  have hsr : t.sendRetired = false := by
    cases hret : t.sendRetired
    · rfl
    · have hd := ((hinv.send_pub t (getElem?_mem hget)).2 hret).1; rw [hd] at hnd; cases hnd
  obtain ⟨t', hget', hrid, hu, _, hcases⟩ := step_req_at hinv hget hs
  have ⟨hsg', hsr'⟩ : t'.sendGen = some g ∧ t'.sendRetired = false := by
    rcases hcases with rfl | ⟨hn, _⟩ | ⟨hg, hs', _⟩ | ⟨hd, _⟩ | ⟨_, hg, hs', _⟩ | ⟨hg, hs', _⟩
    · exact ⟨hsg, hsr⟩
    · rw [hsg] at hn; cases hn
    · exact ⟨hg.trans hsg, hs'.trans hsr⟩
    · rw [hd] at hnd; cases hnd
    · exact ⟨hg.trans hsg, hs'.trans hsr⟩
    · exact ⟨hg.trans hsg, hs'.trans hsr⟩
  have hseat' := hinv'.send_seated t' (getElem?_mem hget') g hsg' hsr'
  rw [hrid, hu] at hseat'
  exact ⟨t', hget', hsg', hsr', hseat'⟩

/-- **Publication data correctness across UUID registration and reuse:** whenever
any tracked request publishes `done_recving = some true`, its `decodeHbm` holds
`Pipeline.good cfg.numLayers` and `t.reqId` is recorded in `decodeTable.doneRecving`. -/
theorem uuidMulti_data_correct {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hp : t.pipe.recv.published = some true) :
    t.pipe.decodeHbm = Pipeline.good cfg.numLayers ∧ t.reqId ∈ st.decodeTable.doneRecving := by
  have hinv := reachable_uuidMultiInv hr
  have ⟨hpinv, hpn⟩ := hinv.reqs_inv t (getElem?_mem hget)
  exact ⟨hpn ▸ (Pipeline.inv_safe hpinv).1 hp, hinv.done_recving_ok t (getElem?_mem hget) hp⟩

/-- **Reverse receive publication soundness:** every `reqId` reported in
`decodeTable.doneRecving` is backed by a tracked request whose receive session
published `some true` and whose `decodeHbm` holds `Pipeline.good cfg.numLayers`. -/
theorem uuidMulti_doneRecving_sound {cfg : UuidTable.Config} {st : UuidMultiState}
    {r : UuidTable.ReqId}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hmem : r ∈ st.decodeTable.doneRecving) :
    ∃ (idx : Nat) (t : TrackedReq), st.reqs[idx]? = some t ∧ t.reqId = r ∧
      t.pipe.recv.published = some true ∧
      t.pipe.decodeHbm = Pipeline.good cfg.numLayers := by
  have hinv := reachable_uuidMultiInv hr
  obtain ⟨idx, t, hget, hrid, hp⟩ := hinv.done_recving_sound r hmem
  have ⟨hpinv, hpn⟩ := hinv.reqs_inv t (getElem?_mem hget)
  exact ⟨idx, t, hget, hrid, hp, hpn ▸ (Pipeline.inv_safe hpinv).1 hp⟩

/-- **Reverse send publication soundness:** every `reqId` reported in
`prefillTable.doneSending` is backed by a tracked request whose send session
published `some true`, settled (`done = true`), and left prefill HBM quiet
(`d2hPending = false ∧ d2hRetired = d2hIssued`). -/
theorem uuidMulti_doneSending_sound {cfg : UuidTable.Config} {st : UuidMultiState}
    {r : UuidTable.ReqId}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hmem : r ∈ st.prefillTable.doneSending) :
    ∃ (idx : Nat) (t : TrackedReq), st.reqs[idx]? = some t ∧ t.reqId = r ∧
      t.pipe.send.published = some true ∧
      t.pipe.send.life.done = true ∧
      t.pipe.send.d2hPending = false ∧
      t.pipe.send.d2hRetired = t.pipe.send.d2hIssued := by
  have hinv := reachable_uuidMultiInv hr
  obtain ⟨idx, t, hget, hrid, hp⟩ := hinv.done_sending_sound r hmem
  have ⟨hpinv, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
  have hpsafe := (Pipeline.inv_safe hpinv).2.2.1 (by simp [hp])
  have hd : t.pipe.send.life.done = true := by
    cases hret : t.sendRetired
    · have := (hinv.send_pub t (getElem?_mem hget)).1 hret; rw [hp] at this; cases this
    · exact ((hinv.send_pub t (getElem?_mem hget)).2 hret).1
  exact ⟨idx, t, hget, hrid, hp, hd, hpsafe.1, hpsafe.2⟩

/-- **Forward send publication completeness:** whenever any tracked request's
send session publishes `done_sending = some true`, its `reqId` is recorded in
`prefillTable.doneSending` and prefill HBM is quiet
(`d2hPending = false ∧ d2hRetired = d2hIssued`). -/
theorem uuidMulti_send_published_ok {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hp : t.pipe.send.published = some true) :
    t.reqId ∈ st.prefillTable.doneSending ∧
    t.pipe.send.d2hPending = false ∧
    t.pipe.send.d2hRetired = t.pipe.send.d2hIssued := by
  have hinv := reachable_uuidMultiInv hr
  have ⟨hpinv, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
  have hpsafe := (Pipeline.inv_safe hpinv).2.2.1 (by simp [hp])
  exact ⟨hinv.done_sending_ok t (getElem?_mem hget) hp, hpsafe.1, hpsafe.2⟩

private theorem step_decodeHbm_quiet {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat} {t : TrackedReq} {ev : UuidMultiEv}
    (hinv : UuidMultiInv cfg st) (hget : st.reqs[idx]? = some t)
    (hp : t.pipe.recv.published ≠ none) (hs : UuidMulti.step st ev = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.pipe.decodeHbm = t.pipe.decodeHbm ∧
      t'.pipe.recv.published ≠ none := by
  have ⟨hpinv, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
  obtain ⟨t', hget', _, _, _, hcases⟩ := step_req_at hinv hget hs
  rcases hcases with rfl | ⟨_, _, _, hps⟩ | ⟨_, _, _, _, hps⟩ | ⟨_, _, _, _, hps⟩ | ⟨_, _, _, _, hps⟩ | ⟨_, _, _, hd, hpub⟩
  · exact ⟨_, hget', rfl, hp⟩
  · exact ⟨t', hget', Pipeline.decodeHbm_quiet hpinv hp hps, Pipeline.step_published_ne_none hps hp⟩
  · exact ⟨t', hget', Pipeline.decodeHbm_quiet hpinv hp hps, Pipeline.step_published_ne_none hps hp⟩
  · exact ⟨t', hget', Pipeline.decodeHbm_quiet hpinv hp hps, Pipeline.step_published_ne_none hps hp⟩
  · exact ⟨t', hget', Pipeline.decodeHbm_quiet hpinv hp hps, Pipeline.step_published_ne_none hps hp⟩
  · exact ⟨t', hget', hd, hpub ▸ hp⟩

private theorem runFrom_decodeHbm_quiet {cfg : UuidTable.Config} {idx : Nat} :
    ∀ (evs : List UuidMultiEv) {st st' : UuidMultiState} {t : TrackedReq},
      UuidMultiInv cfg st → st.reqs[idx]? = some t → t.pipe.recv.published ≠ none →
      (UuidMulti.sys cfg).runFrom st evs = some st' →
      ∃ t', st'.reqs[idx]? = some t' ∧ t'.pipe.decodeHbm = t.pipe.decodeHbm
  | [], _, _, t, _, hget, _, hr => by
    simp [System.runFrom] at hr; subst hr; exact ⟨t, hget, rfl⟩
  | ev :: evs, st, st', t, hinv, hget, hp, hr => by
    simp only [System.runFrom, UuidMulti.sys, List.foldlM_cons] at hr
    cases hse : UuidMulti.step st ev with
    | none => simp [hse] at hr
    | some st₁ =>
      simp only [hse] at hr
      obtain ⟨t₁, hget₁, hd₁, hp₁⟩ := step_decodeHbm_quiet hinv hget hp hse
      obtain ⟨t', hget', hd'⟩ :=
        @runFrom_decodeHbm_quiet cfg idx evs _ _ t₁ (step_uuidMultiInv hinv hse) hget₁ hp₁ hr
      exact ⟨t', hget', hd'.trans hd₁⟩

/-- **Post-publication decoding safety across UUID reuse:** once any tracked
request publishes `done_recving = some true`, its `decodeHbm` remains
`Pipeline.good cfg.numLayers` across all subsequent `startRead`, `notifyForRead`,
transfers, sweeps, and buffer recycling. -/
theorem uuidMulti_attention_safe {cfg : UuidTable.Config} {st st' : UuidMultiState}
    {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t)
    (hp : t.pipe.recv.published = some true)
    (evs : List UuidMultiEv)
    (hrun : (UuidMulti.sys cfg).runFrom st evs = some st') :
    ∃ t', st'.reqs[idx]? = some t' ∧ t'.pipe.decodeHbm = Pipeline.good cfg.numLayers := by
  have hinv := reachable_uuidMultiInv hr
  obtain ⟨t', hget', hd⟩ := runFrom_decodeHbm_quiet evs hinv hget (by simp [hp]) hrun
  exact ⟨t', hget', hd.trans (uuidMulti_data_correct hr hget hp).1⟩

/-! ## Progress: draining any request and retiring both UUID entries -/

private theorem lift_send_step {cfg : UuidTable.Config} {st : UuidMultiState}
    {j : Nat} {tj : TrackedReq} {e : Pipeline.Ev} {p' : Pipeline}
    (hinv : UuidMultiInv cfg st) (hget : st.reqs[j]? = some tj)
    (hsg : tj.sendGen.isSome = true) (hsr : tj.sendRetired = false)
    (hp : Pipeline.step tj.pipe e = some p')
    (hneN : e ≠ .notifyForRead) (hneSP : e ≠ .send .publish) (hneRP : e ≠ .recv .publish)
    (hno_recv : UuidMulti.recvEvOf e = none) :
    ∃ st', UuidMulti.step st (.reqStep j e) = some st' ∧
      UuidMultiInv cfg st' ∧
      st'.reqs[j]? = some { tj with pipe := p' } ∧
      (∀ k, j ≠ k → st'.reqs[k]? = st.reqs[k]?) := by
  cases hgt : tj.sendGen with
  | none => simp [hgt] at hsg
  | some g =>
    have hseat := hinv.send_seated tj (getElem?_mem hget) g hgt hsr
    have ⟨hpinv, _⟩ := hinv.reqs_inv tj (getElem?_mem hget)
    have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hp
    have hproj := (pipe_step_send_recv_reg hneN hp).2
    have hstep_ex : ∃ pre', UuidMulti.step st (.reqStep j e) =
        some { st with prefillTable := pre', reqs := st.reqs.set j { tj with pipe := p' } } := by
      cases e with
      | notifyForRead => exact absurd rfl hneN
      | send se =>
        cases se with
        | publish => exact absurd rfl hneSP
        | _ =>
          let pre' := { st.prefillTable with sendTable := st.prefillTable.sendTable.set tj.uuid (some { reqId := tj.reqId, gen := g, send := p'.send }) }
          refine ⟨pre', ?_⟩
          simp only [UuidMulti.step, UuidMulti.sendEvOf, UuidMulti.recvEvOf, hget, hp, hsg, hsr,
            Bool.not_false, Bool.and_self, ↓reduceIte, UuidTable.step, hseat, hproj.1, hwf,
            Bool.false_eq_true, Option.bind_some, Option.map_some, pre']
      | d2hReady _ | h2hDone _ _ =>
        let pre' := { st.prefillTable with sendTable := st.prefillTable.sendTable.set tj.uuid (some { reqId := tj.reqId, gen := g, send := p'.send }) }
        refine ⟨pre', ?_⟩
        simp only [UuidMulti.step, UuidMulti.sendEvOf, UuidMulti.recvEvOf, hget, hp, hsg, hsr,
          Bool.not_false, Bool.and_self, ↓reduceIte, UuidTable.step, hseat, hproj.1, hwf,
          Bool.false_eq_true, Option.bind_some, Option.map_some, pre']
      | recv _ | h2dBegin _ | h2dIssue _ _ | h2dReady _ => simp [UuidMulti.recvEvOf] at hno_recv
      | pullWait | land _ | reclaim | reseatPrefillStaging | reseatDecodeStaging =>
        exact ⟨st.prefillTable, by
          simp only [UuidMulti.step, UuidMulti.sendEvOf, UuidMulti.recvEvOf, hget, hp, hwf,
            Bool.false_eq_true, ↓reduceIte, Option.bind_some, Option.map_some]⟩
    obtain ⟨_, hstep⟩ := hstep_ex
    exact ⟨_, hstep, step_uuidMultiInv hinv hstep,
      by dsimp only; rw [← hgt]; exact List.getElem?_set_self (lt_length_of_getElem?_eq hget),
      fun _ hk => List.getElem?_set_ne hk⟩

private theorem lift_recv_step {cfg : UuidTable.Config} {st : UuidMultiState}
    {j : Nat} {tj : TrackedReq} {e : Pipeline.Ev} {p' : Pipeline}
    (hinv : UuidMultiInv cfg st) (hget : st.reqs[j]? = some tj)
    (hnr : tj.recvRetired = false)
    (hp : Pipeline.step tj.pipe e = some p')
    (hneN : e ≠ .notifyForRead) (hneSP : e ≠ .send .publish) (hneRP : e ≠ .recv .publish)
    (hno_send : UuidMulti.sendEvOf e = none) :
    ∃ st', UuidMulti.step st (.reqStep j e) = some st' ∧
      UuidMultiInv cfg st' ∧
      st'.reqs[j]? = some { tj with pipe := p' } ∧
      st'.prefillTable = st.prefillTable ∧
      (∀ k, j ≠ k → st'.reqs[k]? = st.reqs[k]?) := by
  have hseat := hinv.recv_seated tj (getElem?_mem hget) hnr
  have ⟨hpinv, _⟩ := hinv.reqs_inv tj (getElem?_mem hget)
  have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hp
  have hproj := (pipe_step_send_recv_reg hneN hp).2
  have hstep_ex : ∃ dec', UuidMulti.step st (.reqStep j e) =
      some { st with decodeTable := dec', reqs := st.reqs.set j { tj with pipe := p' } } := by
    cases e with
    | notifyForRead => exact absurd rfl hneN
    | recv re =>
      cases re with
      | publish => exact absurd rfl hneRP
      | _ =>
        let dec' := { st.decodeTable with
          recvTable := st.decodeTable.recvTable.set tj.uuid (some { reqId := tj.reqId, gen := tj.recvGen, recv := p'.recv }),
          freeSlots := if tj.pipe.recv.life.hasStaging && !p'.recv.life.hasStaging then st.decodeTable.freeSlots + 1 else st.decodeTable.freeSlots }
        refine ⟨dec', ?_⟩
        simp only [UuidMulti.step, UuidMulti.sendEvOf, UuidMulti.recvEvOf, hget, hp, hnr,
          Bool.not_false, ↓reduceIte, UuidTable.step, hseat, hproj.1, hwf,
          Bool.false_eq_true, Option.bind_some, Option.map_some, dec']
    | h2dBegin _ | h2dIssue _ _ | h2dReady _ =>
      let dec' := { st.decodeTable with
        recvTable := st.decodeTable.recvTable.set tj.uuid (some { reqId := tj.reqId, gen := tj.recvGen, recv := p'.recv }),
        freeSlots := if tj.pipe.recv.life.hasStaging && !p'.recv.life.hasStaging then st.decodeTable.freeSlots + 1 else st.decodeTable.freeSlots }
      refine ⟨dec', ?_⟩
      simp only [UuidMulti.step, UuidMulti.sendEvOf, UuidMulti.recvEvOf, hget, hp, hnr,
        Bool.not_false, ↓reduceIte, UuidTable.step, hseat, hproj.1, hwf,
        Bool.false_eq_true, Option.bind_some, Option.map_some, dec']
    | send _ | d2hReady _ | h2hDone _ _ => simp [UuidMulti.sendEvOf] at hno_send
    | pullWait | land _ | reclaim | reseatPrefillStaging | reseatDecodeStaging =>
      exact ⟨st.decodeTable, by
        simp only [UuidMulti.step, UuidMulti.sendEvOf, UuidMulti.recvEvOf, hget, hp, hwf,
          Bool.false_eq_true, ↓reduceIte, Option.bind_some, Option.map_some]⟩
  obtain ⟨_, hstep⟩ := hstep_ex
  exact ⟨_, hstep, step_uuidMultiInv hinv hstep,
    by simpa using List.getElem?_set_self (lt_length_of_getElem?_eq hget),
    rfl,
    fun _ hk => List.getElem?_set_ne hk⟩

private theorem can_drain_send_and_sweep {cfg : UuidTable.Config} {st : UuidMultiState}
    {j : Nat} {tj : TrackedReq}
    (hinv : UuidMultiInv cfg st) (hget : st.reqs[j]? = some tj)
    (hsg : tj.sendGen.isSome = true) (hsr : tj.sendRetired = false) :
    ∃ evs st' tj',
      (UuidMulti.sys cfg).runFrom st evs = some st' ∧
      UuidMultiInv cfg st' ∧
      st'.reqs[j]? = some tj' ∧
      tj'.sendGen = tj.sendGen ∧ tj'.sendRetired = true ∧
      tj'.pipe.send.life.done = true ∧ tj'.pipe.send.published ≠ none ∧
      tj'.pipe.send.life.hasStaging = false ∧
      tj'.pipe.recv = tj.pipe.recv ∧
      tj'.uuid = tj.uuid ∧ tj'.recvRetired = tj.recvRetired ∧
      st'.prefillTable.sendTable[tj.uuid]? = some none ∧
      (∀ k, j ≠ k → st'.reqs[k]? = st.reqs[k]?) := by
  have hlt_u : tj.uuid < cfg.numUuids := hinv.uuid_lt tj (getElem?_mem hget)
  have hcan_cancel : ∃ evc stc tjc,
      (UuidMulti.sys cfg).runFrom st evc = some stc ∧
      UuidMultiInv cfg stc ∧ stc.reqs[j]? = some tjc ∧
      tjc.sendGen = tj.sendGen ∧ tjc.sendRetired = false ∧
      tjc.pipe.send.life.draining = true ∧
      tjc.pipe.recv = tj.pipe.recv ∧ tjc.uuid = tj.uuid ∧ tjc.recvRetired = tj.recvRetired ∧
      (∀ k, j ≠ k → stc.reqs[k]? = st.reqs[k]?) := by
    cases hd : tj.pipe.send.life.draining
    · have hp : Pipeline.step tj.pipe (.send .cancel) = some { tj.pipe with send := tj.pipe.send.finish false } := rfl
      obtain ⟨stc, hsc, hinvc, hgetc, hfrc⟩ :=
        lift_send_step hinv hget hsg hsr hp (by intro c; cases c) (by intro c; cases c) (by intro c; cases c) rfl
      have ⟨hpinv, _⟩ := hinv.reqs_inv tj (getElem?_mem hget)
      exact ⟨[.reqStep j (.send .cancel)], stc,
        { tj with pipe := { tj.pipe with send := tj.pipe.send.finish false } },
        by simp [System.runFrom, UuidMulti.sys, hsc],
        hinvc, hgetc, rfl, hsr, hpinv.send.life.finishOnceLocked_draining false, rfl, rfl, rfl, hfrc⟩
    · exact ⟨[], st, tj, rfl, hinv, hget, rfl, hsr, hd, rfl, rfl, rfl, fun _ _ => rfl⟩
  obtain ⟨evc, stc, tjc, hrc, hinvc, hgetc, hsgc, hsrc, hdrc, hrecvc, huuc, hretc, hfrc⟩ := hcan_cancel
  have hdrain := (UuidMulti.sys cfg).settles_of_rank
    (Inv := fun s => ∃ tx, UuidMultiInv cfg s ∧ s.reqs[j]? = some tx ∧
      tx.sendGen = tj.sendGen ∧ tx.sendRetired = false ∧ tx.pipe.send.life.draining = true ∧
      tx.pipe.recv = tj.pipe.recv ∧ tx.uuid = tj.uuid ∧ tx.recvRetired = tj.recvRetired ∧
      (∀ k, j ≠ k → s.reqs[k]? = st.reqs[k]?))
    (Done := fun s => ∃ tx, s.reqs[j]? = some tx ∧ tx.pipe.send.life.done = true)
    (fun s => match s.reqs[j]? with | some tx => Send.drainRank tx.pipe.send | none => 0)
    (fun s ⟨tx, hi, hg, hxsg, hxsr, hxdr, hxr, hxu, hxret, hfr⟩ hnd => by
      have hndone : tx.pipe.send.life.done = false := by
        cases hbd : tx.pipe.send.life.done
        · rfl
        · exact absurd ⟨tx, hg, hbd⟩ hnd
      have ⟨hpinv, _⟩ := hi.reqs_inv tx (getElem?_mem hg)
      obtain ⟨e, p', hpe, hpdr, hprecv, hlt_r⟩ := Pipeline.drain_send_step hpinv hxdr hndone
      have hneN : e ≠ .notifyForRead := by
        intro hc; subst hc; dsimp only [Pipeline.step, Pipeline.notifyForRead] at hpe
        split at hpe; · injection hpe with h'; subst h'; simp [Send.drainRank] at hlt_r
        · cases hpe
      have hneSP : e ≠ .send .publish := by
        intro hc; subst hc; simp [Pipeline.step, Pipeline.sendStep, Send.step, Send.publish, hndone] at hpe
      have hneRP : e ≠ .recv .publish := by
        intro hc; subst hc; dsimp only [Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish] at hpe
        split at hpe; · injection hpe with h'; subst h'; simp [Send.drainRank] at hlt_r
        · cases hpe
      have hno_recv : UuidMulti.recvEvOf e = none := by
        cases e <;> try rfl
        all_goals
          have hse := (pipe_step_send_recv_reg hneN hpe).2.2
          rw [hse] at hlt_r; exact absurd hlt_r (Nat.lt_irrefl _)
      obtain ⟨s₁, hs₁, hi₁, hg₁, hfr₁⟩ :=
        lift_send_step hi hg (hxsg ▸ hsg) hxsr hpe hneN hneSP hneRP hno_recv
      exact ⟨.reqStep j e, s₁, hs₁,
        ⟨{ tx with pipe := p' }, hi₁, hg₁, hxsg, hxsr, hpdr, hprecv.trans hxr, hxu, hxret,
          fun k hk => (hfr₁ k hk).trans (hfr k hk)⟩,
        by simp [hg, hg₁, hlt_r]⟩)
    ⟨tjc, hinvc, hgetc, hsgc, hsrc, hdrc, hrecvc, huuc, hretc, hfrc⟩
  obtain ⟨evd, std, hrd, ⟨txd, hid, hgd, hxdsg, hxdsr, _, hxdr, hxdu, hxdret, hfrd⟩, ⟨txd', hgd', hdone_d⟩⟩ := hdrain
  rw [hgd, Option.some.injEq] at hgd'; subst hgd'
  cases hgt : txd.sendGen with
  | none => rw [hgt] at hxdsg; rw [← hxdsg] at hsg; simp at hsg
  | some g =>
    have hseat := hid.send_seated txd (getElem?_mem hgd) g hgt hxdsr
    have hpubn := (hid.send_pub txd (getElem?_mem hgd)).1 hxdsr
    have ⟨hpinv_d, _⟩ := hid.reqs_inv txd (getElem?_mem hgd)
    have hstg_d : txd.pipe.send.life.hasStaging = false := by
      rw [hpinv_d.send.life.staging, hdone_d]; rfl
    let pre' : UuidTable.State :=
      { std.prefillTable with
        sendTable := std.prefillTable.sendTable.set txd.uuid none
        doneSending := (UuidTable.recordSendReport std.prefillTable.doneSending
          std.prefillTable.failedRecving txd.reqId txd.pipe.send.life.statusOk).1
        failedRecving := (UuidTable.recordSendReport std.prefillTable.doneSending
          std.prefillTable.failedRecving txd.reqId txd.pipe.send.life.statusOk).2 }
    let p' : Pipeline :=
      { txd.pipe with send := { txd.pipe.send with published := some txd.pipe.send.life.statusOk } }
    let tj' : TrackedReq := { txd with pipe := p', sendRetired := true }
    let st' : UuidMultiState :=
      { std with prefillTable := pre', reqs := std.reqs.set j tj' }
    have hsw : UuidMulti.step std (.sweepSend j) = some st' := by
      simp [UuidMulti.step, hgd, hgt, hxdsr, UuidTable.step, hseat, hdone_d,
        Pipeline.step, Pipeline.sendStep, Send.step, Send.publish, hpubn, pre', p', tj', st']
    have hget' : st'.reqs[j]? = some tj' := List.getElem?_set_self (lt_length_of_getElem?_eq hgd)
    have hrun' := (UuidMulti.sys cfg).runFrom_append (evc ++ evd) [.sweepSend j]
      ((UuidMulti.sys cfg).runFrom_append evc evd hrc hrd)
      (by simp [System.runFrom, UuidMulti.sys, hsw]; rfl)
    exact ⟨evc ++ evd ++ [.sweepSend j], st', tj', hrun', step_uuidMultiInv hid hsw, hget',
      hxdsg, rfl, hdone_d, by simp [tj', p'], hstg_d, hxdr, hxdu, hxdret,
      by simp [st', pre', hxdu, List.getElem?_set_self (hid.pre_send_len ▸ hlt_u)],
      fun k hk => (List.getElem?_set_ne hk).trans (hfrd k hk)⟩

private theorem can_drain_recv_and_sweep {cfg : UuidTable.Config} {st : UuidMultiState}
    {j : Nat} {tj : TrackedReq}
    (hinv : UuidMultiInv cfg st) (hget : st.reqs[j]? = some tj)
    (hnr : tj.recvRetired = false) :
    ∃ evs st' tj',
      (UuidMulti.sys cfg).runFrom st evs = some st' ∧
      UuidMultiInv cfg st' ∧
      st'.reqs[j]? = some tj' ∧
      st'.prefillTable = st.prefillTable ∧
      tj'.recvRetired = true ∧
      tj'.pipe.recv.life.done = true ∧ tj'.pipe.recv.published ≠ none ∧
      tj'.pipe.recv.life.hasStaging = false ∧
      tj'.sendGen = tj.sendGen ∧ tj'.sendRetired = tj.sendRetired ∧
      tj'.pipe.send = tj.pipe.send := by
  have hcan_cancel : ∃ evc stc tjc,
      (UuidMulti.sys cfg).runFrom st evc = some stc ∧
      UuidMultiInv cfg stc ∧ stc.reqs[j]? = some tjc ∧
      stc.prefillTable = st.prefillTable ∧
      tjc.recvRetired = false ∧ tjc.pipe.recv.life.draining = true ∧
      tjc.sendGen = tj.sendGen ∧ tjc.sendRetired = tj.sendRetired ∧ tjc.pipe.send = tj.pipe.send := by
    cases hd : tj.pipe.recv.life.draining
    · have hp : Pipeline.step tj.pipe (.recv .cancel) =
          some { tj.pipe with recv := { tj.pipe.recv with life := tj.pipe.recv.life.finishLocked false } } := rfl
      obtain ⟨stc, hsc, hinvc, hgetc, hpre_c, _⟩ :=
        lift_recv_step hinv hget hnr hp (by intro c; cases c) (by intro c; cases c) (by intro c; cases c) rfl
      exact ⟨[.reqStep j (.recv .cancel)], stc,
        { tj with pipe := { tj.pipe with recv := { tj.pipe.recv with life := tj.pipe.recv.life.finishLocked false } } },
        by simp [System.runFrom, UuidMulti.sys, hsc],
        hinvc, hgetc, hpre_c, hnr, Transfer.Lifecycle.finishLocked_draining false tj.pipe.recv.life, rfl, rfl, rfl⟩
    · exact ⟨[], st, tj, rfl, hinv, hget, rfl, hnr, hd, rfl, rfl, rfl⟩
  obtain ⟨evc, stc, tjc, hrc, hinvc, hgetc, hprec, hnrc, hdrc, hsgc, hsrc, hsc_eq⟩ := hcan_cancel
  have hdrain := (UuidMulti.sys cfg).settles_of_rank
    (Inv := fun s => ∃ tx, UuidMultiInv cfg s ∧ s.reqs[j]? = some tx ∧
      s.prefillTable = st.prefillTable ∧
      tx.recvRetired = false ∧ tx.pipe.recv.life.draining = true ∧
      tx.sendGen = tj.sendGen ∧ tx.sendRetired = tj.sendRetired ∧ tx.pipe.send = tj.pipe.send)
    (Done := fun s => ∃ tx, s.reqs[j]? = some tx ∧ tx.pipe.recv.life.done = true)
    (fun s => match s.reqs[j]? with | some tx => Recv.drainRank tx.pipe.recv | none => 0)
    (fun s ⟨tx, hi, hg, hpre_s, hxnr, hxdr, hxsg, hxsr, hxs⟩ hnd => by
      have hndone : tx.pipe.recv.life.done = false := by
        cases hbd : tx.pipe.recv.life.done
        · rfl
        · exact absurd ⟨tx, hg, hbd⟩ hnd
      have ⟨hpinv, _⟩ := hi.reqs_inv tx (getElem?_mem hg)
      obtain ⟨e, p', hpe, hpdr, hpsend, hlt_r⟩ := Pipeline.drain_recv_step hpinv hxdr hndone
      have hneN : e ≠ .notifyForRead := by
        intro hc; subst hc; dsimp only [Pipeline.step, Pipeline.notifyForRead] at hpe
        split at hpe; · injection hpe with h'; subst h'; simp [Recv.drainRank] at hlt_r
        · cases hpe
      have hneSP : e ≠ .send .publish := by
        intro hc; subst hc; dsimp only [Pipeline.step, Pipeline.sendStep, Send.step, Send.publish] at hpe
        split at hpe; · injection hpe with h'; subst h'; simp [Recv.drainRank] at hlt_r
        · cases hpe
      have hneRP : e ≠ .recv .publish := by
        intro hc; subst hc; simp [Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish, hndone] at hpe
      have hno_send : UuidMulti.sendEvOf e = none := by
        cases e <;> try rfl
        all_goals
          have hre := (pipe_step_send_recv_reg hneN hpe).2.2
          rw [hre] at hlt_r; exact absurd hlt_r (Nat.lt_irrefl _)
      obtain ⟨s₁, hs₁, hi₁, hg₁, hpre₁, _⟩ :=
        lift_recv_step hi hg hxnr hpe hneN hneSP hneRP hno_send
      exact ⟨.reqStep j e, s₁, hs₁,
        ⟨{ tx with pipe := p' }, hi₁, hg₁, hpre₁.trans hpre_s, hxnr, hpdr, hxsg, hxsr, hpsend.trans hxs⟩,
        by simp [hg, hg₁, hlt_r]⟩)
    ⟨tjc, hinvc, hgetc, hprec, hnrc, hdrc, hsgc, hsrc, hsc_eq⟩
  obtain ⟨evd, std, hrd, ⟨txd, hid, hgd, hpred, hxdnr, _, hxdsg, hxdsr, hxds⟩, ⟨txd', hgd', hdone_d⟩⟩ := hdrain
  rw [hgd, Option.some.injEq] at hgd'; subst hgd'
  have hseat := hid.recv_seated txd (getElem?_mem hgd) hxdnr
  have hpubn := (hid.recv_pub txd (getElem?_mem hgd)).1 hxdnr
  have ⟨hpinv_d, _⟩ := hid.reqs_inv txd (getElem?_mem hgd)
  have hstg_d : txd.pipe.recv.life.hasStaging = false := by
    rw [hpinv_d.recv.life.staging, hdone_d]; rfl
  let dec' : UuidTable.State :=
    { std.decodeTable with
      recvTable := std.decodeTable.recvTable.set txd.uuid none
      doneRecving := (UuidTable.recordRecvReport std.decodeTable.doneRecving
        std.decodeTable.failedRecving txd.reqId txd.pipe.recv.life.statusOk).1
      failedRecving := (UuidTable.recordRecvReport std.decodeTable.doneRecving
        std.decodeTable.failedRecving txd.reqId txd.pipe.recv.life.statusOk).2 }
  let p' : Pipeline :=
    { txd.pipe with recv := { txd.pipe.recv with published := some txd.pipe.recv.life.statusOk } }
  let tj' : TrackedReq := { txd with pipe := p', recvRetired := true }
  let st' : UuidMultiState :=
    { std with decodeTable := dec', reqs := std.reqs.set j tj' }
  have hsw : UuidMulti.step std (.sweepRecv j) = some st' := by
    simp [UuidMulti.step, hgd, hxdnr, UuidTable.step, hseat, hdone_d,
      Pipeline.step, Pipeline.recvStep, Recv.step, Recv.publish, hpubn, dec', p', tj', st']
  have hget' : st'.reqs[j]? = some tj' := List.getElem?_set_self (lt_length_of_getElem?_eq hgd)
  have hrun' := (UuidMulti.sys cfg).runFrom_append (evc ++ evd) [.sweepRecv j]
    ((UuidMulti.sys cfg).runFrom_append evc evd hrc hrd)
    (by simp [System.runFrom, UuidMulti.sys, hsw]; rfl)
  exact ⟨evc ++ evd ++ [.sweepRecv j], st', tj', hrun', step_uuidMultiInv hid hsw, hget',
    hpred, rfl, hdone_d, by simp [tj', p'], hstg_d, hxdsg, hxdsr, hxds⟩

/-- **Consumer-only progress without `notifyForRead`:** from any reachable state
and any tracked request `idx`, the receive session can drain, release its
`StagingBlockAllocator` slot, and sweep `decodeTable` in finitely many steps
without touching `prefillTable` or requiring the producer to call `notifyForRead`. -/
theorem uuidMulti_recv_progress {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t) :
    ∃ evs st' t',
      (UuidMulti.sys cfg).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some t' ∧
      st'.prefillTable = st.prefillTable ∧
      t'.recvRetired = true ∧
      t'.pipe.recv.life.done = true ∧
      t'.pipe.recv.life.hasStaging = false ∧
      t'.pipe.recv.published ≠ none := by
  have hinv := reachable_uuidMultiInv hr
  cases hnr : t.recvRetired
  · obtain ⟨evs, st', t', hrun, _, hget', hpre', hret', hd', hp', hstg', _, _, _⟩ :=
      can_drain_recv_and_sweep hinv hget hnr
    exact ⟨evs, st', t', hrun, hget', hpre', hret', hd', hstg', hp'⟩
  · have ⟨hd, hp⟩ := (hinv.recv_pub t (getElem?_mem hget)).2 hnr
    have ⟨hpinv, _⟩ := hinv.reqs_inv t (getElem?_mem hget)
    exact ⟨[], st, t, rfl, hget, rfl, hnr, hd, by rw [hpinv.recv.life.staging, hd]; rfl, hp⟩

/-- **Progress and buffer release across UUID registration and reuse:** from any
reachable state and any tracked request `idx`, there exists a finite trace that
registers the send offer if needed (first draining and sweeping any incumbent
send offer on the same UUID), drains both sessions, sweeps both UUID tables, and
reaches `HandedOff` with `sendRetired = true` and `recvRetired = true`, enabling
both `.recyclePrefill idx` and `.recycleAll idx`. -/
theorem uuidMulti_progress {cfg : UuidTable.Config} {st : UuidMultiState}
    {idx : Nat} {t : TrackedReq}
    (hr : (UuidMulti.sys cfg).Reachable st)
    (hget : st.reqs[idx]? = some t) :
    ∃ evs st' t',
      (UuidMulti.sys cfg).runFrom st evs = some st' ∧
      st'.reqs[idx]? = some t' ∧
      Pipeline.HandedOff t'.pipe ∧
      t'.sendRetired = true ∧ t'.recvRetired = true ∧
      (UuidMulti.step st' (.recyclePrefill idx)).isSome = true ∧
      (UuidMulti.step st' (.recycleAll idx)).isSome = true := by
  have hinv := reachable_uuidMultiInv hr
  have hult := hinv.uuid_lt t (getElem?_mem hget)
  have hstep1 : ∃ ev1 st1 t1,
      (UuidMulti.sys cfg).runFrom st ev1 = some st1 ∧
      UuidMultiInv cfg st1 ∧ st1.reqs[idx]? = some t1 ∧
      t1.sendGen.isSome = true := by
    cases hsg : t.sendGen with
    | some g => exact ⟨[], st, t, rfl, hinv, hget, by simp [hsg]⟩
    | none =>
      have hclear : ∃ ev0 st0 t0,
          (UuidMulti.sys cfg).runFrom st ev0 = some st0 ∧
          UuidMultiInv cfg st0 ∧ st0.reqs[idx]? = some t0 ∧
          t0.sendGen = none ∧ t0.uuid = t.uuid ∧
          st0.prefillTable.sendTable[t.uuid]? = some none := by
        cases htbl : st.prefillTable.sendTable[t.uuid]? with
        | none =>
          have hge : st.prefillTable.sendTable.length ≤ t.uuid := List.getElem?_eq_none_iff.mp htbl
          rw [hinv.pre_send_len] at hge
          exact absurd hge (Nat.not_le_of_gt hult)
        | some opt =>
          cases opt with
          | none => exact ⟨[], st, t, rfl, hinv, hget, hsg, rfl, htbl⟩
          | some e =>
            obtain ⟨j, tj, hgj, hj_u, hj_sg, hj_sr⟩ := hinv.send_table_owned t.uuid e htbl
            have hne_ji : j ≠ idx := fun heq => by
              subst heq; rw [hget, Option.some.injEq] at hgj; subst hgj; rw [hsg] at hj_sg; cases hj_sg
            obtain ⟨ev0, st0, _, hr0, hi0, _, _, _, _, _, _, _, _, _, hnone0, hfr0⟩ :=
              can_drain_send_and_sweep hinv hgj (by simp [hj_sg]) hj_sr
            exact ⟨ev0, st0, t, hr0, hi0, (hfr0 idx hne_ji).trans hget, hsg, rfl, hj_u ▸ hnone0⟩
      obtain ⟨ev0, st0, t0, hr0, hi0, hg0, hsg0, hu0, hnone0⟩ := hclear
      have hsu0 := hi0.send_unreg t0 (getElem?_mem hg0) hsg0
      have hrt0 : st0.prefillTable.recvTable[t0.uuid]? = some none := by
        rw [hi0.pre_recv_empty, hu0]; exact replicate_none_getElem?_eq hult
      have hnotif : (UuidMulti.step st0 (.notifyForRead idx)).isSome = true := by
        rw [hu0] at hrt0
        simp [UuidMulti.step, hg0, hsg0, UuidTable.step, hu0, hnone0, hrt0,
          Pipeline.step, Pipeline.notifyForRead, hsu0.2.1]
      obtain ⟨st1, hst1⟩ := Option.isSome_iff_exists.mp hnotif
      have hget1 : ∃ t1, st1.reqs[idx]? = some t1 ∧ t1.sendGen.isSome = true := by
        dsimp only [UuidMulti.step] at hst1
        simp only [hg0, hsg0] at hst1
        obtain ⟨_, _, hs'⟩ := Option.bind_eq_some_iff.mp hst1
        obtain ⟨_, _, hs''⟩ := Option.map_eq_some_iff.mp hs'
        subst hs''
        exact ⟨_, List.getElem?_set_self (lt_length_of_getElem?_eq hg0), rfl⟩
      obtain ⟨t1, hg1, hsg1⟩ := hget1
      exact ⟨ev0 ++ [.notifyForRead idx], st1, t1,
        (UuidMulti.sys cfg).runFrom_append ev0 [.notifyForRead idx] hr0
          (by simp [System.runFrom, UuidMulti.sys, hst1]),
        step_uuidMultiInv hi0 hst1, hg1, hsg1⟩
  obtain ⟨ev1, st1, t1, hr1, hi1, hg1, hsg1⟩ := hstep1
  have hstep2 : ∃ ev2 st2 t2,
      (UuidMulti.sys cfg).runFrom st1 ev2 = some st2 ∧
      UuidMultiInv cfg st2 ∧ st2.reqs[idx]? = some t2 ∧
      t2.sendRetired = true ∧ t2.pipe.send.life.done = true ∧
      t2.pipe.send.published ≠ none ∧ t2.pipe.send.life.hasStaging = false := by
    cases hsr : t1.sendRetired
    · obtain ⟨ev2, st2, t2, hr2, hi2, hg2, _, hsr2, hd2, hp2, hst2, _, _, _, _⟩ :=
        can_drain_send_and_sweep hi1 hg1 hsg1 hsr
      exact ⟨ev2, st2, t2, hr2, hi2, hg2, hsr2, hd2, hp2, hst2⟩
    · have ⟨hd, hp⟩ := (hi1.send_pub t1 (getElem?_mem hg1)).2 hsr
      have ⟨hpinv, _⟩ := hi1.reqs_inv t1 (getElem?_mem hg1)
      exact ⟨[], st1, t1, rfl, hi1, hg1, hsr, hd, hp, by rw [hpinv.send.life.staging, hd]; rfl⟩
  obtain ⟨ev2, st2, t2, hr2, hi2, hg2, hsr2, hdS2, hpS2, hstS2⟩ := hstep2
  have hstep3 : ∃ ev3 st3 t3,
      (UuidMulti.sys cfg).runFrom st2 ev3 = some st3 ∧
      UuidMultiInv cfg st3 ∧ st3.reqs[idx]? = some t3 ∧
      t3.sendRetired = true ∧ t3.recvRetired = true ∧
      Pipeline.HandedOff t3.pipe := by
    cases hnr : t2.recvRetired
    · obtain ⟨ev3, st3, t3, hr3, hi3, hg3, _, hnr3, hdR3, hpR3, hstR3, _, hsr3, hs_eq⟩ :=
        can_drain_recv_and_sweep hi2 hg2 hnr
      exact ⟨ev3, st3, t3, hr3, hi3, hg3, hsr3.trans hsr2, hnr3,
        ⟨hs_eq.symm ▸ hstS2, hstR3, hs_eq.symm ▸ hpS2, hpR3⟩⟩
    · have ⟨hdR, hpR⟩ := (hi2.recv_pub t2 (getElem?_mem hg2)).2 hnr
      have ⟨hpinv, _⟩ := hi2.reqs_inv t2 (getElem?_mem hg2)
      exact ⟨[], st2, t2, rfl, hi2, hg2, hsr2, hnr,
        ⟨hstS2, by rw [hpinv.recv.life.staging, hdR]; rfl, hpS2, hpR⟩⟩
  obtain ⟨ev3, st3, t3, hr3, _, hg3, hsr3, hnr3, hhand⟩ := hstep3
  refine ⟨ev1 ++ ev2 ++ ev3, st3, t3,
    (UuidMulti.sys cfg).runFrom_append (ev1 ++ ev2) ev3
      ((UuidMulti.sys cfg).runFrom_append ev1 ev2 hr1 hr2) hr3,
    hg3, hhand, hsr3, hnr3, ?_, ?_⟩
  · simp [UuidMulti.step, hg3, hhand.prefillReleased, hsr3]
  · simp [UuidMulti.step, hg3, hhand, hsr3, hnr3]

end TpuSyncVerify.Transfer.PrefillDecode.UuidMultiRequest

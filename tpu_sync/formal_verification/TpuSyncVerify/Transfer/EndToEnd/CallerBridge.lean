import TpuSyncVerify.Transfer.Caller

/-!
# Caller-side bridge lemmas for end-to-end `poll_stats()` composition

Small, path-independent lemmas over `TpuSyncVerify.Transfer.Caller` used via
`EndToEnd/Coupled.lean` by both `EndToEnd/PrefillDecode.lean` and
`EndToEnd/Reshard.lean`:

* **`CallerNoEarlyFree`**: the serving engine never frees producer or consumer
  HBM before `poll_stats()` publishes the corresponding session outcome.
* **Publication frame lemmas**: how `pOutcome`, `dOutcome`, `promote`, and
  `finish` read or preserve `sendPub` and `recvPub`.
* **Caller-local drain (`caller_can_release_dHeld`)**: once `recvPub ≠ none`,
  at most two caller-local events (`promote`, `finish`) release `dHeld`
  without touching either publication field or breaking `Caller.Inv` /
  `CallerNoEarlyFree`.
-/

namespace TpuSyncVerify.Transfer.EndToEnd

open TpuSyncVerify.Transfer

/-- The serving engine still holds producer HBM until `sendPub ≠ none`, and
still holds consumer HBM until `recvPub ≠ none`. -/
def CallerNoEarlyFree (s : Caller.S) : Prop :=
  (s.sendPub = none → s.pHeld = true) ∧ (s.recvPub = none → s.dHeld = true)

theorem callerNoEarlyFree_init : CallerNoEarlyFree Caller.init :=
  ⟨fun _ => rfl, fun _ => rfl⟩

theorem callerNoEarlyFree_pOutcome {cfg : Caller.Cfg} {ok : Bool} {s s' : Caller.S}
    (hne : CallerNoEarlyFree s) (hs : Caller.pOutcome cfg ok s = some s') :
    CallerNoEarlyFree s' := by
  unfold Caller.pOutcome at hs
  split at hs
  · simp only [Option.some.injEq] at hs
    subst hs
    refine ⟨?_, ?_⟩
    · intro hp; unfold Caller.applySend at hp; split at hp <;> cases hp
    · intro hr
      unfold Caller.applySend at hr ⊢
      split at hr
      · split <;> exact hne.2 hr
      · split <;> exact hne.2 hr
  · cases hs

theorem callerNoEarlyFree_dOutcome {cfg : Caller.Cfg} {ok : Bool} {s s' : Caller.S}
    (hne : CallerNoEarlyFree s) (hs : Caller.dOutcome cfg ok s = some s') :
    CallerNoEarlyFree s' := by
  unfold Caller.dOutcome at hs
  split at hs
  · simp only [Option.some.injEq] at hs
    subst hs
    refine ⟨?_, ?_⟩
    · intro hp
      have ⟨hpH, hsP⟩ := Caller.applyRecv_p cfg.policy (cfg.conn.onRecv ok) { s with recvPub := some ok }
      rw [hpH]
      rw [hsP] at hp
      exact hne.1 hp
    · intro hr
      have hrP : (Caller.applyRecv cfg.policy (cfg.conn.onRecv ok) { s with recvPub := some ok }).recvPub =
          some ok := by
        unfold Caller.applyRecv
        have h1 : ∀ p t, (Caller.applyLoadError p t).recvPub = t.recvPub := by
          intro p t; unfold Caller.applyLoadError; split <;> cases p <;> simp
        have h2 : ∀ t, (Caller.applyFinishedRecving t).recvPub = t.recvPub := by
          intro t; unfold Caller.applyFinishedRecving; split <;> simp
        split <;> split <;> simp [h1, h2]
      rw [hrP] at hr; cases hr
  · cases hs

theorem callerNoEarlyFree_promote {s s' : Caller.S}
    (hinv : Caller.Inv s) (hne : CallerNoEarlyFree s) (hs : Caller.promote s = some s') :
    CallerNoEarlyFree s' := by
  unfold Caller.promote at hs
  split at hs
  · rename_i hw
    have hpub : s.recvPub ≠ none := by
      intro hn
      have hfin := (hinv.d_none hn).2.1
      rw [hw.2] at hfin
      cases hfin
    split at hs <;> simp only [Option.some.injEq] at hs <;> subst hs
    · exact ⟨hne.1, fun hn => absurd hn hpub⟩
    · exact ⟨hne.1, fun hn => absurd hn hpub⟩
  · cases hs

theorem callerNoEarlyFree_finish {s s' : Caller.S}
    (hinv : Caller.Inv s) (hne : CallerNoEarlyFree s) (hs : Caller.finish s = some s') :
    CallerNoEarlyFree s' := by
  unfold Caller.finish at hs
  split at hs
  · simp only [Option.some.injEq] at hs
    subst hs
    refine ⟨hne.1, ?_⟩
    intro hn
    have hfin := (hinv.d_none hn).2.1
    simp [hfin, hne.2 hn]
  · rename_i hdec
    simp only [Option.some.injEq] at hs
    subst hs
    have hpub : s.recvPub = some true := hinv.d_dec hdec
    exact ⟨hne.1, fun hn => by simp [hpub] at hn⟩
  · rename_i hrec
    simp only [Option.some.injEq] at hs
    subst hs
    refine ⟨hne.1, ?_⟩
    intro hn
    have hst := (hinv.d_none hn).1
    simp [hrec] at hst
  · cases hs

/-- Under `Caller.Inv`, once `sendPub ≠ none`, producer HBM has been released. -/
theorem pHeld_false_of_sendPub_ne_none {s : Caller.S}
    (hinv : Caller.Inv s) (hpub : s.sendPub ≠ none) : s.pHeld = false := by
  cases hp : s.pHeld
  · rfl
  · exact absurd (hinv.p hp) hpub

/-! ## Publication frame lemmas -/

theorem pOutcome_pubs {cfg : Caller.Cfg} {ok : Bool} {s s' : Caller.S}
    (hs : Caller.pOutcome cfg ok s = some s') :
    s.sendPub = none ∧ s'.sendPub = some ok ∧ s'.recvPub = s.recvPub := by
  unfold Caller.pOutcome at hs
  split at hs
  · rename_i hn
    simp only [Option.some.injEq] at hs
    subst hs
    refine ⟨hn, ?_, ?_⟩ <;> (unfold Caller.applySend; split <;> rfl)
  · cases hs

theorem dOutcome_pubs {cfg : Caller.Cfg} {ok : Bool} {s s' : Caller.S}
    (hs : Caller.dOutcome cfg ok s = some s') :
    s.recvPub = none ∧ s'.recvPub = some ok ∧ s'.sendPub = s.sendPub := by
  unfold Caller.dOutcome at hs
  split at hs
  · rename_i hn
    simp only [Option.some.injEq] at hs
    subst hs
    have hsP := (Caller.applyRecv_p cfg.policy (cfg.conn.onRecv ok) { s with recvPub := some ok }).2
    have hrP : (Caller.applyRecv cfg.policy (cfg.conn.onRecv ok) { s with recvPub := some ok }).recvPub =
        some ok := by
      unfold Caller.applyRecv
      have h1 : ∀ p t, (Caller.applyLoadError p t).recvPub = t.recvPub := by
        intro p t; unfold Caller.applyLoadError; split <;> cases p <;> simp
      have h2 : ∀ t, (Caller.applyFinishedRecving t).recvPub = t.recvPub := by
        intro t; unfold Caller.applyFinishedRecving; split <;> simp
      split <;> split <;> simp [h1, h2]
    exact ⟨hn, hrP, hsP⟩
  · cases hs

theorem promote_pubs {s s' : Caller.S} (hs : Caller.promote s = some s') :
    s'.sendPub = s.sendPub ∧ s'.recvPub = s.recvPub := by
  unfold Caller.promote at hs
  split at hs
  · split at hs <;> simp only [Option.some.injEq] at hs <;> subst hs <;> exact ⟨rfl, rfl⟩
  · cases hs

theorem finish_pubs {s s' : Caller.S} (hs : Caller.finish s = some s') :
    s'.sendPub = s.sendPub ∧ s'.recvPub = s.recvPub := by
  unfold Caller.finish at hs
  split at hs
  · simp only [Option.some.injEq] at hs; subst hs; exact ⟨rfl, rfl⟩
  · simp only [Option.some.injEq] at hs; subst hs; exact ⟨rfl, rfl⟩
  · simp only [Option.some.injEq] at hs; subst hs; exact ⟨rfl, rfl⟩
  · cases hs

/-! ## Caller-local drain after `recvPub ≠ none` -/

/-- Caller-local events that do not step the TPU Sync pipeline. -/
inductive LocalEv where
  | promote
  | finish
  deriving Repr, DecidableEq

def applyLocalEv (s : Caller.S) : LocalEv → Option Caller.S
  | .promote => Caller.promote s
  | .finish => Caller.finish s

def runLocal (s : Caller.S) (evs : List LocalEv) : Option Caller.S :=
  evs.foldlM applyLocalEv s

/-- Once `recvPub ≠ none`, at most two caller-local events (`promote`, `finish`)
release `dHeld` while preserving `sendPub`, `recvPub`, `Caller.Inv`, and
`CallerNoEarlyFree`. -/
theorem caller_can_release_dHeld {s : Caller.S}
    (hinv : Caller.Inv s) (hne : CallerNoEarlyFree s) (hpub : s.recvPub ≠ none) :
    ∃ (evs : List LocalEv) (s' : Caller.S),
      evs.length ≤ 2 ∧
      runLocal s evs = some s' ∧
      s'.dHeld = false ∧
      s'.pHeld = s.pHeld ∧
      s'.sendPub = s.sendPub ∧
      s'.recvPub = s.recvPub ∧
      Caller.Inv s' ∧
      CallerNoEarlyFree s' := by
  cases hst : s.dStatus with
  | waitingRemoteKv =>
    have hfin : s.dFinRecv = true := hinv.d_wait hpub hst
    cases hfail : s.dFailRecv with
    | true =>
      let s₁ : Caller.S :=
        { s with dStatus := .recomputing, dHeld := false, dFinRecv := false, dFailRecv := false }
      have hp : Caller.promote s = some s₁ := by
        simp [Caller.promote, hst, hfin, hfail, s₁]
      refine ⟨[.promote], s₁, by decide, ?_, rfl, rfl, rfl, rfl,
        Caller.inv_promote hinv hp, callerNoEarlyFree_promote hinv hne hp⟩
      simp [runLocal, applyLocalEv, hp]
    | false =>
      let s₁ : Caller.S := { s with dStatus := .decoding, dFinRecv := false }
      let s₂ : Caller.S := { s₁ with dStatus := .finished, dHeld := false }
      have hp : Caller.promote s = some s₁ := by
        simp [Caller.promote, hst, hfin, hfail, s₁]
      have hf : Caller.finish s₁ = some s₂ := by
        simp [Caller.finish, s₁, s₂]
      have hinv₁ := Caller.inv_promote hinv hp
      have hne₁ := callerNoEarlyFree_promote hinv hne hp
      refine ⟨[.promote, .finish], s₂, by decide, ?_, rfl, rfl, rfl, rfl,
        Caller.inv_finish hinv₁ hf, callerNoEarlyFree_finish hinv₁ hne₁ hf⟩
      simp [runLocal, applyLocalEv, hp, hf]
  | decoding =>
    let s₁ : Caller.S := { s with dStatus := .finished, dHeld := false }
    have hf : Caller.finish s = some s₁ := by
      simp [Caller.finish, hst, s₁]
    refine ⟨[.finish], s₁, by decide, ?_, rfl, rfl, rfl, rfl,
      Caller.inv_finish hinv hf, callerNoEarlyFree_finish hinv hne hf⟩
    simp [runLocal, applyLocalEv, hf]
  | recomputing =>
    exact ⟨[], s, by decide, rfl, hinv.d_rec hst, rfl, rfl, rfl, hinv, hne⟩
  | finished =>
    exact ⟨[], s, by decide, rfl, hinv.d_fin hpub hst, rfl, rfl, rfl, hinv, hne⟩

end TpuSyncVerify.Transfer.EndToEnd

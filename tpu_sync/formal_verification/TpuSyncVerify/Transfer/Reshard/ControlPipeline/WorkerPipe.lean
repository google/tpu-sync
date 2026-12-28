import TpuSyncVerify.Transfer.Reshard.ControlPipeline.CoordPipe

/-! # `ControlPipeline.WorkerPipe`: worker chain folding composed with `K` pipelines

Part of `TpuSyncVerify.Transfer.Reshard.ControlPipeline`; the module docstring
and source map live in `ControlPipeline.lean`. -/

namespace TpuSyncVerify.Transfer.Reshard.ControlPipeline

open TpuSyncVerify
open TpuSyncVerify.Transfer.Reshard
open TpuSyncVerify.Transfer.Reshard.SubPlanChain

/-! ## Pigeonhole helper -/

private def markList (K : Nat) : List Nat → List Bool
  | [] => List.replicate K false
  | x :: xs => (markList K xs).set x true

private theorem markList_length (K : Nat) : ∀ l : List Nat, (markList K l).length = K
  | [] => by simp [markList]
  | _ :: xs => by simp [markList, markList_length K xs]

private theorem markList_getElem?_true {K : Nat} :
    ∀ {l : List Nat} {i : Nat}, (markList K l)[i]? = some true ↔ i ∈ l ∧ i < K
  | [], _ => by
    constructor
    · intro h; exact (not_mem_replicate_false h).elim
    · intro ⟨hm, _⟩; cases hm
  | x :: xs, i => by
    simp only [markList, List.mem_cons]
    by_cases hix : i = x
    · subst hix
      constructor
      · intro h
        by_cases hlt : i < K
        · exact ⟨Or.inl rfl, hlt⟩
        · have hge : ((markList K xs).set i true).length ≤ i := by
            rw [List.length_set, markList_length]; omega
          rw [List.getElem?_eq_none hge] at h; cases h
      · intro ⟨_, hlt⟩
        exact List.getElem?_set_self (by rw [markList_length]; exact hlt)
    · rw [List.getElem?_set_ne (Ne.symm hix), markList_getElem?_true]
      simp [hix]

private theorem markList_getElem?_false {K : Nat} {l : List Nat} {i : Nat}
    (hni : i ∉ l) (hlt : i < K) : (markList K l)[i]? = some false := by
  have hlt' : i < (markList K l).length := by rw [markList_length]; exact hlt
  have hget := List.getElem?_eq_getElem hlt'
  cases hb : (markList K l)[i]
  · rw [hget, hb]
  · rw [hb] at hget
    exact absurd (markList_getElem?_true.mp hget).1 hni

private theorem countTrue_markList {K : Nat} :
    ∀ {l : List Nat}, l.Nodup → (∀ x ∈ l, x < K) → countTrue (markList K l) = l.length
  | [], _, _ => countTrue_replicate_false K
  | x :: xs, hn, hlt => by
    rw [List.nodup_cons] at hn
    have ih := countTrue_markList hn.2 (fun y hy => hlt y (List.mem_cons_of_mem x hy))
    have hfx := markList_getElem?_false hn.1 (hlt x List.mem_cons_self)
    simp only [markList, countTrue_set_true hfx, ih, List.length_cons]

private theorem mem_of_nodup_lt_length_ge {K : Nat} {l : List Nat}
    (hn : l.Nodup) (hlt : ∀ x ∈ l, x < K) (hlen : K ≤ l.length) :
    ∀ i < K, i ∈ l := by
  intro i hi
  have hc := countTrue_markList hn hlt
  have hle : countTrue (markList K l) ≤ K := by
    have := countTrue_le_length (markList K l)
    rwa [markList_length] at this
  have heq : countTrue (markList K l) = (markList K l).length := by
    rw [markList_length]; omega
  have ht : (markList K l)[i]? = some true :=
    all_true_of_countTrue_eq_length heq i (by rw [markList_length]; exact hi)
  exact (markList_getElem?_true.mp ht).1

/-! ## `WorkerPipe` (`WorkerState × List Pipeline`) -/

/-- Synchronized state pairing a worker's `sub_plan_chains_` folding state with
`K` window `Reshard.Pipeline` instances (window `i` uses UUID `i`). -/
structure WorkerPipeState where
  worker : WorkerState
  windows : List Pipeline
  deriving Repr, DecidableEq

/-- Events of `WorkerPipe`. -/
inductive WorkerPipeEv where
  | registerWindow (i : Nat)
  | beginOp (i : Nat)
  | latchDrain (i : Nat) (ok : Bool)
  | settleWindow (i : Nat) (ok : Bool)
  | poll (stalled : Bool)
  | pollMidSettle (stalled : Bool) (midSettle : List Nat)
  | winStep (i : Nat) (e : Pipeline.Ev)
  deriving Repr, DecidableEq

namespace WorkerPipe

def init (K : Nat) (ranks peerCounts : List Nat) (startArmed : Bool := true) :
    WorkerPipeState :=
  { worker := WorkerState.init
    windows := List.replicate K
      (if startArmed then Pipeline.init ranks peerCounts else Pipeline.initUnarmed ranks peerCounts) }

def pubIsOk (ws : List Pipeline) (u : Nat) : Bool :=
  match ws[u]? with
  | some p => p.recv.published == some true
  | none => false

def step (wStep : WorkerState → WorkerEv → Option WorkerState)
    (st : WorkerPipeState) : WorkerPipeEv → Option WorkerPipeState
  | .registerWindow i =>
    (wStep st.worker (.registerSubPlan i i st.windows.length)).map fun w' =>
      { st with worker := w' }
  | .beginOp i =>
    (wStep st.worker (.beginOp i)).map fun w' => { st with worker := w' }
  | .latchDrain i ok =>
    (wStep st.worker (.latchDrain i ok)).map fun w' => { st with worker := w' }
  | .settleWindow i ok =>
    match st.windows[i]? with
    | some p =>
      if p.recv.published == some ok then
        (wStep st.worker (.settleSession i ok)).map fun w' => { st with worker := w' }
      else none
    | none => none
  | .poll stalled =>
    (wStep st.worker (.poll stalled)).map fun w' => { st with worker := w' }
  | .pollMidSettle stalled midSettle =>
    let midOk := midSettle.all fun u =>
      !st.worker.sessions.any (fun s => s.uuid == u && s.ok) || pubIsOk st.windows u
    if midOk then
      (wStep st.worker (.pollMidSettle stalled midSettle)).map fun w' => { st with worker := w' }
    else none
  | .winStep i e =>
    match st.windows[i]? with
    | none => none
    | some p =>
      (Pipeline.step p e).map fun p' =>
        let ws' := st.windows.set i p'
        if !Pipeline.isRecycleEv e && Pipeline.wroteReleased p p' then
          { st with windows := ws'.map Pipeline.corruptBuffers }
        else
          { st with windows := ws' }

def sysShipping (K : Nat) (ranks peerCounts : List Nat) (startArmed : Bool := true) :
    System WorkerPipeState WorkerPipeEv :=
  ⟨init K ranks peerCounts startArmed, step WorkerState.step⟩

def sysRestricted (K : Nat) (ranks peerCounts : List Nat) (startArmed : Bool := true) :
    System WorkerPipeState WorkerPipeEv :=
  ⟨init K ranks peerCounts startArmed, step WorkerState.stepRestricted⟩

def sysWaitOpen (K : Nat) (ranks peerCounts : List Nat) (startArmed : Bool := true) :
    System WorkerPipeState WorkerPipeEv :=
  ⟨init K ranks peerCounts startArmed, step WorkerState.stepSweepWaitsForOpen⟩

end WorkerPipe

/-! ## Shared data-plane linkage invariant -/

private def ChainSlotsOk (K : Nat) (c : ChainProgress) : Prop :=
  (c.subSessions = [] ∨ c.subSessions.length = K) ∧
  ∀ (i u : Nat), c.subSessions[i]? = some (some u) → u = i

private def DoneLogOk (K : Nat) (ws : List Pipeline) (log : List (Nat × List Nat)) : Prop :=
  ∀ e ∈ log, e.1 = K ∧ ∀ i ∈ e.2, ∃ p, ws[i]? = some p ∧ p.recv.published = some true

structure WorkerPipeBaseInv (ranks peerCounts : List Nat) (K : Nat) (st : WorkerPipeState) :
    Prop where
  k_pos : 0 < K
  valid : Pipeline.validConfig ranks peerCounts = true
  len_eq : st.windows.length = K
  wins_inv : ∀ p ∈ st.windows, Pipeline.Inv p ∧ p.numPools = ranks.length
  sess_window : ∀ s ∈ st.worker.sessions, s.uuid = s.index ∧ s.index < K ∧ s.count = K
  sess_ok_pub : ∀ s ∈ st.worker.sessions, s.done = true → s.ok = true →
    ∃ p, st.windows[s.index]? = some p ∧ p.recv.published = some true
  chain_slots : ChainSlotsOk K st.worker.chain
  done_reports_log : st.worker.doneReports = st.worker.doneLog.length
  done_log_pub : DoneLogOk K st.windows st.worker.doneLog

private theorem workerPipeBaseInv_init {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true) :
    WorkerPipeBaseInv ranks peerCounts K (WorkerPipe.init K ranks peerCounts startArmed) where
  k_pos := hK
  valid := hvalid
  len_eq := by simp [WorkerPipe.init]
  wins_inv := by
    intro p hp
    simp only [WorkerPipe.init, List.mem_replicate] at hp
    rw [hp.2]
    exact Pipeline.inv_freshPipeline startArmed hvalid
  sess_window := fun _ h => by cases h
  sess_ok_pub := fun _ h => by cases h
  chain_slots := ⟨Or.inl rfl, fun _ _ h => by cases h⟩
  done_reports_log := rfl
  done_log_pub := fun _ h => by cases h

private theorem noteSubPlanRegistered_chainSlots {K i : Nat} {c : ChainProgress}
    (hi : i < K) (hc : ChainSlotsOk K c) :
    ChainSlotsOk K (noteSubPlanRegistered c i i K).1 := by
  unfold noteSubPlanRegistered
  split
  · exact ⟨Or.inl rfl, fun _ _ h => by cases h⟩
  · let base : ChainProgress :=
      if i == 0 then { present := true, anchored := true }
      else if c.present then c
      else { present := true }
    have hbase : ChainSlotsOk K base := by
      dsimp only [base]
      by_cases h0 : (i == 0) = true
      · simp only [h0, ↓reduceIte]; exact ⟨Or.inl rfl, fun _ _ h => by cases h⟩
      · simp only [h0, Bool.false_eq_true, ↓reduceIte]
        by_cases hp : c.present = true
        · simp only [hp, ↓reduceIte]; exact hc
        · simp only [hp, Bool.false_eq_true, ↓reduceIte]
          exact ⟨Or.inl rfl, fun _ _ h => by cases h⟩
    have hneed : max base.subSessions.length (max K (i + 1)) = K := by
      rcases hbase.1 with hnil | hlen
      · rw [hnil]; simp; omega
      · rw [hlen]; omega
    have hgrow_len : (growTo base.subSessions K).length = K := by
      unfold growTo
      rcases hbase.1 with hnil | hlen
      · simp [hnil]
      · simp [hlen]
    have hgoal : ChainSlotsOk K
        { base with subSessions := (growTo base.subSessions
            (max base.subSessions.length (max K (i + 1)))).set i (some i) } := by
      rw [hneed]
      refine ⟨Or.inr (by rw [List.length_set, hgrow_len]), ?_⟩
      intro j u hju
      by_cases hji : j = i
      · subst hji
        rw [List.getElem?_set_self (by omega), Option.some.injEq, Option.some.injEq] at hju
        exact hju.symm
      · rw [List.getElem?_set_ne (Ne.symm hji)] at hju
        unfold growTo at hju
        by_cases hjlt : j < base.subSessions.length
        · rw [List.getElem?_append_left hjlt] at hju
          exact hbase.2 j u hju
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hjlt), List.getElem?_replicate] at hju
          split at hju <;> cases hju
    by_cases h0 : (i == 0) = true
    · simpa [base, h0] using hgoal
    · by_cases hp : c.present = true <;> simpa [base, h0, hp] using hgoal

private theorem slotSettledOk_pub {K : Nat} {ws : List Pipeline}
    {ss : List SubSession} {slots : List (Option Nat)} {i : Nat}
    (hslots : ChainSlotsOk K { subSessions := slots })
    (hsw : ∀ s ∈ ss, s.uuid = s.index ∧ s.index < K ∧ s.count = K)
    (hpub : ∀ s ∈ ss, s.done = true → s.ok = true →
      ∃ p, ws[s.index]? = some p ∧ p.recv.published = some true)
    (hok : slotSettledOk ss (slots.getD i none) = true) :
    ∃ p, ws[i]? = some p ∧ p.recv.published = some true := by
  cases hg : slots[i]? with
  | none => simp [List.getD, hg, slotSettledOk] at hok
  | some opt =>
    cases opt with
    | none => simp [List.getD, hg, slotSettledOk] at hok
    | some u =>
      simp only [List.getD, Option.getD, hg, slotSettledOk] at hok
      rw [List.any_eq_true] at hok
      obtain ⟨s, hs, hcond⟩ := hok
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      obtain ⟨⟨hsu, hsd⟩, hsok⟩ := hcond
      have hui : u = i := hslots.2 i u hg
      have hidx : s.index = i := (hsw s hs).1.symm.trans (hsu.trans hui)
      exact hidx ▸ hpub s hs hsd hsok

private theorem terminal_ok {K : Nat} {ws : List Pipeline} {ss : List SubSession}
    {acc : WorkerState.SweepAcc} {s : SubSession} {c' : ChainProgress} {term : Terminal}
    (hslots : ChainSlotsOk K acc.chain)
    (hdone : acc.done = acc.log.length)
    (hlog : DoneLogOk K ws acc.log)
    (hsw : ∀ t ∈ ss, t.uuid = t.index ∧ t.index < K ∧ t.count = K)
    (hpub : ∀ t ∈ ss, t.done = true → t.ok = true →
      ∃ p, ws[t.index]? = some p ∧ p.recv.published = some true)
    (hs_mem : s ∈ ss) (hs_done : s.done = true)
    (hterm : (c', term) = recordTerminal acc.chain ss s ∨
             (c', term) = recordTerminalWaitOpen acc.chain ss s) :
    let touched := acc.touched || (acc.chain.present && acc.chain.subSessions.contains (some s.uuid))
    let acc' : WorkerState.SweepAcc :=
      match (c', term) with
      | (c', .done k idx) => { acc with chain := c', done := acc.done + 1, log := acc.log ++ [(k, idx)], touched }
      | (c', .failed) => { acc with chain := c', fail := acc.fail + 1, touched }
      | (c', .direct true) => { acc with chain := c', done := acc.done + 1, log := acc.log ++ [(max 1 s.count, [s.index])], touched }
      | (c', .direct false) => { acc with chain := c', fail := acc.fail + 1, touched }
      | (c', .stray true) => { acc with chain := c', done := acc.done + 1, log := acc.log ++ [(max 1 s.count, [s.index])], touched }
      | (c', .stray false) => { acc with chain := c', fail := acc.fail + 1, touched }
      | (c', _) => { acc with chain := c', touched }
    ChainSlotsOk K acc'.chain ∧ acc'.done = acc'.log.length ∧ DoneLogOk K ws acc'.log := by
  have hs_idx := hsw s hs_mem
  have hsingle : s.ok = true → DoneLogOk K ws (acc.log ++ [(max 1 s.count, [s.index])]) := by
    intro hok e he
    rcases List.mem_append.mp he with he | he
    · exact hlog e he
    · simp only [List.mem_singleton] at he; subst he
      refine ⟨by rw [hs_idx.2.2]; omega, ?_⟩
      intro i hi; simp only [List.mem_singleton] at hi; subst hi
      exact hpub s hs_mem hs_done hok
  have hwait_eq :
      recordTerminalWaitOpen acc.chain ss s = recordTerminal acc.chain ss s ∨
      recordTerminalWaitOpen acc.chain ss s = (acc.chain, .alreadyReported) := by
    unfold recordTerminalWaitOpen recordTerminal
    by_cases h1 : acc.chain.present = true
    · simp only [h1, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      by_cases h2 : acc.chain.subSessions.contains (some s.uuid) = true
      · simp only [h2, Bool.not_true, Bool.false_eq_true, ↓reduceIte, true_or]
      · simp only [h2, Bool.not_false, ↓reduceIte]
        by_cases h3 : acc.chain.anchored = true
        · simp only [h3, ↓reduceIte, true_or]
        · simp only [h3, Bool.false_eq_true, ↓reduceIte]
          by_cases h4 : (acc.chain.failed || acc.chain.completed) = true <;>
            simp [h4]
    · simp [h1]
  have hspec :
      (c'.subSessions = acc.chain.subSessions ∨ c'.subSessions = []) ∧
      (∀ k idx, term = .done k idx →
        c'.subSessions = [] ∧ k = acc.chain.subSessions.length ∧
        acc.chain.subSessions ≠ [] ∧
        idx = settledSlots ss acc.chain.subSessions) ∧
      (term = .direct true ∨ term = .stray true → s.ok = true) := by
    have ht : (c', term) = recordTerminal acc.chain ss s ∨
              (c', term) = (acc.chain, .alreadyReported) := by
      rcases hterm with ht | ht
      · exact Or.inl ht
      · rcases hwait_eq with heq | heq <;> rw [heq] at ht
        · exact Or.inl ht
        · exact Or.inr ht
    rcases ht with ht | ht
    · unfold recordTerminal at ht
      by_cases h1 : acc.chain.present = true
      · simp only [h1, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ht
        by_cases h2 : acc.chain.subSessions.contains (some s.uuid) = true
        · simp only [h2, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ht
          have hne : acc.chain.subSessions ≠ [] := fun hn => by simp [hn] at h2
          by_cases h3 : (acc.chain.failed || acc.chain.completed) = true
          · simp only [h3, ↓reduceIte, Prod.mk.injEq] at ht
            obtain ⟨rfl, rfl⟩ := ht
            exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> cases h)⟩
          · simp only [h3, Bool.false_eq_true, ↓reduceIte] at ht
            by_cases h4 : s.ok = true
            · simp only [h4, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at ht
              by_cases h5 : ((settledSlots ss acc.chain.subSessions).length == acc.chain.subSessions.length) = true
              · simp only [h5, ↓reduceIte, Prod.mk.injEq] at ht
                obtain ⟨rfl, rfl⟩ := ht
                exact ⟨Or.inr rfl, (fun _ _ h => by cases h; exact ⟨rfl, rfl, hne, rfl⟩),
                  (fun h => by rcases h with h | h <;> cases h)⟩
              · simp only [h5, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at ht
                obtain ⟨rfl, rfl⟩ := ht
                exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> cases h)⟩
            · simp only [h4, Bool.not_false, ↓reduceIte, Prod.mk.injEq] at ht
              obtain ⟨rfl, rfl⟩ := ht
              exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> cases h)⟩
        · simp only [h2, Bool.not_false, ↓reduceIte] at ht
          by_cases h3 : acc.chain.anchored = true
          · simp only [h3, ↓reduceIte, Prod.mk.injEq] at ht
            obtain ⟨rfl, rfl⟩ := ht
            exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> cases h)⟩
          · simp only [h3, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at ht
            obtain ⟨rfl, rfl⟩ := ht
            exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> injection h)⟩
      · simp only [h1, Bool.not_false, ↓reduceIte, Prod.mk.injEq] at ht
        obtain ⟨rfl, rfl⟩ := ht
        exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> injection h)⟩
    · injection ht with h1 h2; subst h1; subst h2
      exact ⟨Or.inl rfl, (fun _ _ h => by cases h), (fun h => by rcases h with h | h <;> cases h)⟩
  have hcs : ChainSlotsOk K c' := by
    rcases hspec.1 with hsame | hnil
    · exact ⟨by simpa [hsame] using hslots.1, fun i u hi => hslots.2 i u (by simpa [hsame] using hi)⟩
    · exact ⟨Or.inl hnil, fun _ _ hi => by simp [hnil] at hi⟩
  cases term with
  | done k idx =>
    obtain ⟨_, rfl, hne, rfl⟩ := hspec.2.1 k idx rfl
    refine ⟨hcs, by simp [hdone], ?_⟩
    intro e he
    rcases List.mem_append.mp he with he | he
    · exact hlog e he
    · simp only [List.mem_singleton] at he; subst he
      refine ⟨hslots.1.resolve_left hne, ?_⟩
      intro i hi
      simp only [settledSlots, List.mem_filter, List.mem_range] at hi
      exact slotSettledOk_pub (slots := acc.chain.subSessions) hslots hsw hpub hi.2
  | direct b =>
    cases b
    · exact ⟨hcs, hdone, hlog⟩
    · exact ⟨hcs, by simp [hdone], hsingle (hspec.2.2 (Or.inl rfl))⟩
  | stray b =>
    cases b
    · exact ⟨hcs, hdone, hlog⟩
    · exact ⟨hcs, by simp [hdone], hsingle (hspec.2.2 (Or.inr rfl))⟩
  | supersededIgnored | alreadyReported | settledPartial | failed =>
    exact ⟨hcs, hdone, hlog⟩

private theorem fold_record_ok {K : Nat} {ws : List Pipeline} {ss : List SubSession}
    (stepFn : List SubSession → WorkerState.SweepAcc → SubSession → WorkerState.SweepAcc)
    (hstep : ∀ acc s, ChainSlotsOk K acc.chain → acc.done = acc.log.length → DoneLogOk K ws acc.log →
      s ∈ ss → s.done = true →
      let acc' := stepFn ss acc s
      ChainSlotsOk K acc'.chain ∧ acc'.done = acc'.log.length ∧ DoneLogOk K ws acc'.log) :
    ∀ (settled : List SubSession) (acc : WorkerState.SweepAcc),
      (∀ s ∈ settled, s ∈ ss ∧ s.done = true) →
      ChainSlotsOk K acc.chain → acc.done = acc.log.length → DoneLogOk K ws acc.log →
      let acc' := settled.foldl (stepFn ss) acc
      ChainSlotsOk K acc'.chain ∧ acc'.done = acc'.log.length ∧ DoneLogOk K ws acc'.log
  | [], _, _, hsl, hd, hl => ⟨hsl, hd, hl⟩
  | s :: rest, acc, hs, hsl, hd, hl => by
    have ⟨hsm, hsd⟩ := hs s List.mem_cons_self
    have ⟨hsl₁, hd₁, hl₁⟩ := hstep acc s hsl hd hl hsm hsd
    exact fold_record_ok stepFn hstep rest (stepFn ss acc s)
      (fun t ht => hs t (List.mem_cons_of_mem s ht)) hsl₁ hd₁ hl₁

private theorem sweepStalledChain_slots {K : Nat} {c : ChainProgress} {anyOpen : Bool}
    (h : ChainSlotsOk K c) : ChainSlotsOk K (sweepStalledChain c anyOpen).1 := by
  unfold sweepStalledChain
  split; · exact h
  split; · exact ⟨Or.inl rfl, fun _ _ hx => by cases hx⟩
  split; · exact h
  · exact ⟨Or.inl rfl, fun _ _ hx => by cases hx⟩

private theorem sweepStalledChainWaitOpen_slots {K : Nat} {c : ChainProgress}
    {anyOpen anyReq : Bool} (h : ChainSlotsOk K c) :
    ChainSlotsOk K (sweepStalledChainWaitOpen c anyOpen anyReq).1 := by
  unfold sweepStalledChainWaitOpen
  repeat' (first | exact h | exact ⟨Or.inl rfl, fun _ _ hx => by cases hx⟩ | split)

private theorem applyDeadlineArm_fields (s : SubSession) :
    (applyDeadlineArm s).uuid = s.uuid ∧
    (applyDeadlineArm s).index = s.index ∧
    (applyDeadlineArm s).count = s.count ∧
    ((applyDeadlineArm s).ok = true → s.ok = true) ∧
    ((applyDeadlineArm s).done = true → (applyDeadlineArm s).ok = true → s.done = true) := by
  unfold applyDeadlineArm
  by_cases h1 : (s.retired || s.done || s.draining) = true
  · simp [h1]; exact fun hd _ => hd
  · by_cases h2 : s.inFlight = true <;> simp [h1, h2]

private theorem ss_window_of_baseInv {ranks peerCounts : List Nat} {K : Nat}
    {st : WorkerPipeState} {stalled : Bool} {ss : List SubSession}
    (h : WorkerPipeBaseInv ranks peerCounts K st)
    (hss_def : ss = if stalled then st.worker.sessions.map applyDeadlineArm else st.worker.sessions) :
    ∀ t ∈ ss, t.uuid = t.index ∧ t.index < K ∧ t.count = K := by
  intro t ht; rw [hss_def] at ht
  by_cases hst : stalled = true
  · simp only [hst, ↓reduceIte, List.mem_map] at ht
    obtain ⟨s, hs, rfl⟩ := ht
    have ⟨hu, hi, hc, _, _⟩ := applyDeadlineArm_fields s
    rw [hu, hi, hc]; exact h.sess_window s hs
  · simp only [hst, Bool.false_eq_true, ↓reduceIte] at ht
    exact h.sess_window t ht

private theorem ss_ok_pub_of_baseInv {ranks peerCounts : List Nat} {K : Nat}
    {st : WorkerPipeState} {stalled : Bool} {ss : List SubSession}
    (h : WorkerPipeBaseInv ranks peerCounts K st)
    (hss_def : ss = if stalled then st.worker.sessions.map applyDeadlineArm else st.worker.sessions) :
    ∀ t ∈ ss, t.done = true → t.ok = true →
      ∃ p, st.windows[t.index]? = some p ∧ p.recv.published = some true := by
  intro t ht htd htok; rw [hss_def] at ht
  by_cases hst : stalled = true
  · simp only [hst, ↓reduceIte, List.mem_map] at ht
    obtain ⟨s, hs, rfl⟩ := ht
    have ⟨_, hi, _, hok, hdn⟩ := applyDeadlineArm_fields s
    rw [hi]; exact h.sess_ok_pub s hs (hdn htd htok) (hok htok)
  · simp only [hst, Bool.false_eq_true, ↓reduceIte] at ht
    exact h.sess_ok_pub t ht htd htok

private theorem workerPipe_poll_post_baseInv {ranks peerCounts : List Nat} {K : Nat}
    {st : WorkerPipeState} {stalled : Bool} {midSettle : List Nat}
    {ss : List SubSession} {r : WorkerState.SweepAcc} {c2 : ChainProgress} {fail' : Nat}
    (h : WorkerPipeBaseInv ranks peerCounts K st)
    (hmid : ∀ u ∈ midSettle,
      (∀ s ∈ st.worker.sessions, s.uuid = u → s.ok = true → False) ∨
      WorkerPipe.pubIsOk st.windows u = true)
    (hss_def : ss = if stalled then st.worker.sessions.map applyDeadlineArm else st.worker.sessions)
    (hrec : ChainSlotsOk K r.chain ∧ r.done = r.log.length ∧ DoneLogOk K st.windows r.log)
    (hc2 : ChainSlotsOk K c2) :
    WorkerPipeBaseInv ranks peerCounts K
      { st with worker :=
          { st.worker with
            doneReports := st.worker.doneReports + r.done
            failReports := fail'
            doneLog := st.worker.doneLog ++ r.log
            sessions := (ss.map fun s => if s.done then { s with retired := true } else s).map
              (WorkerState.applyMidSettle midSettle)
            chain := c2 } } := by
  have hss_w := ss_window_of_baseInv h hss_def
  have hss_pub := ss_ok_pub_of_baseInv h hss_def
  refine ⟨h.k_pos, h.valid, h.len_eq, h.wins_inv, ?_, ?_, hc2,
    by simp [h.done_reports_log, hrec.2.1],
    fun e he => (List.mem_append.mp he).elim (h.done_log_pub e) (hrec.2.2 e)⟩
  · intro s'' hs''
    obtain ⟨s', hs', rfl⟩ := List.mem_map.mp hs''
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
    have ⟨hu, hi, hc⟩ := hss_w s hs
    unfold WorkerState.applyMidSettle
    by_cases hsd : s.done = true
    · by_cases hmc : midSettle.contains s.uuid = true <;>
        (simp only [hsd, hmc, ↓reduceIte, Bool.false_eq_true]; exact ⟨hu, hi, hc⟩)
    · by_cases hmc : midSettle.contains s.uuid = true <;>
        (simp only [hsd, hmc, ↓reduceIte, Bool.false_eq_true]; exact ⟨hu, hi, hc⟩)
  · intro s'' hs'' hd hok
    obtain ⟨s', hs', rfl⟩ := List.mem_map.mp hs''
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
    unfold WorkerState.applyMidSettle at hd hok ⊢
    by_cases hmc : midSettle.contains (if s.done = true then { s with retired := true } else s).uuid = true
    · simp only [hmc, ↓reduceIte] at hok ⊢
      have huuid_eq : (if s.done = true then { s with retired := true } else s).uuid = s.uuid := by
        cases s.done <;> rfl
      have hmem : s.uuid ∈ midSettle := List.contains_iff_mem.mp (huuid_eq ▸ hmc)
      have hs_orig_ok : ∃ s0 ∈ st.worker.sessions, s0.uuid = s.uuid ∧ s0.ok = true := by
        rw [hss_def] at hs
        by_cases hst : stalled = true
        · simp only [hst, ↓reduceIte, List.mem_map] at hs
          obtain ⟨s0, hs0, hs0eq⟩ := hs
          have ⟨hu, _, _, hok0, _⟩ := applyDeadlineArm_fields s0
          refine ⟨s0, hs0, by rw [← hs0eq]; exact hu.symm, ?_⟩
          have hs_ok : s.ok = true := by cases hsd : s.done <;> simp_all
          exact hok0 (by rw [hs0eq]; exact hs_ok)
        · simp only [hst, Bool.false_eq_true, ↓reduceIte] at hs
          exact ⟨s, hs, rfl, by cases hsd : s.done <;> simp_all⟩
      obtain ⟨s0, hs0, hu0, hok0⟩ := hs_orig_ok
      rcases hmid s.uuid hmem with hno | hpok
      · exact (hno s0 hs0 hu0 hok0).elim
      · have hidx : s.index = s.uuid := (hss_w s hs).1.symm
        cases hg : st.windows[s.uuid]? with
        | none => simp [WorkerPipe.pubIsOk, hg] at hpok
        | some p =>
          simp only [WorkerPipe.pubIsOk, hg, beq_iff_eq] at hpok
          have hi_eq : (if s.done = true then { s with retired := true } else s).index = s.uuid := by
            cases s.done <;> exact hidx
          exact ⟨p, by rw [hi_eq]; exact hg, hpok⟩
    · simp only [hmc, Bool.false_eq_true, ↓reduceIte] at hd hok ⊢
      cases hs_d : s.done
      · simp only [hs_d, Bool.false_eq_true, ↓reduceIte] at hd
      · simp only [hs_d, ↓reduceIte] at hd hok ⊢; exact hss_pub s hs hs_d hok

private theorem workerPipe_poll_baseInv {ranks peerCounts : List Nat} {K : Nat}
    {st : WorkerPipeState} {w' : WorkerState} {stalled : Bool} {midSettle : List Nat}
    (h : WorkerPipeBaseInv ranks peerCounts K st)
    (hmid : ∀ u ∈ midSettle,
      (∀ s ∈ st.worker.sessions, s.uuid = u → s.ok = true → False) ∨
      WorkerPipe.pubIsOk st.windows u = true)
    (hp : WorkerState.pollCore {} st.worker stalled midSettle = some w') :
    WorkerPipeBaseInv ranks peerCounts K { st with worker := w' } := by
  unfold WorkerState.pollCore at hp
  split at hp; · cases hp
  dsimp only at hp
  generalize hss : (if ({} : WorkerState.Guards).deadlineArm && stalled then
      st.worker.sessions.map applyDeadlineArm else st.worker.sessions) = ss at hp
  split at hp; · cases hp
  generalize hr : WorkerState.recordAll st.worker.chain ss
      (ss.filter fun s => s.done && !s.retired) = r at hp
  split at hp; · cases hp
  generalize hssMid : ((ss.map fun s => if s.done then { s with retired := true } else s).map
      (WorkerState.applyMidSettle midSettle)) = ssMid at hp
  generalize hr2 : (if stalled && !r.touched then
      sweepStalledChain r.chain (anyOpenSlot ssMid r.chain.subSessions)
    else (r.chain, .notSwept)) = r2 at hp
  rcases r2 with ⟨c2, sweep⟩
  injection hp with hw'; subst hw'
  have hss_def : ss = if stalled then st.worker.sessions.map applyDeadlineArm else st.worker.sessions := by
    simpa using hss.symm
  have hss_w := ss_window_of_baseInv h hss_def
  have hss_pub := ss_ok_pub_of_baseInv h hss_def
  have hrec : ChainSlotsOk K r.chain ∧ r.done = r.log.length ∧ DoneLogOk K st.windows r.log := by
    rw [← hr]
    exact fold_record_ok WorkerState.recordStep
      (fun acc s hsl hd hl hsm hsd => by
        dsimp only [WorkerState.recordStep]
        cases hrt : recordTerminal acc.chain ss s with
        | mk c' term =>
          exact terminal_ok hsl hd hl hss_w hss_pub hsm hsd (Or.inl hrt.symm))
      (ss.filter fun s => s.done && !s.retired) { chain := st.worker.chain }
      (fun s hs => by
        have hm := List.mem_filter.mp hs; simp only [Bool.and_eq_true] at hm; exact ⟨hm.1, hm.2.1⟩)
      h.chain_slots rfl (fun _ hx => by cases hx)
  have hc2 : ChainSlotsOk K c2 := by
    by_cases hsw : (stalled && !r.touched) = true
    · simp only [hsw, ↓reduceIte] at hr2
      have hc2_eq : c2 = (sweepStalledChain r.chain (anyOpenSlot ssMid r.chain.subSessions)).1 :=
        (congrArg Prod.fst hr2).symm
      rw [hc2_eq]; exact sweepStalledChain_slots hrec.1
    · simp only [hsw, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at hr2
      rw [← hr2.1]; exact hrec.1
  subst hssMid
  exact workerPipe_poll_post_baseInv h hmid hss_def hrec hc2

private theorem workerPipe_pollWaitOpen_baseInv {ranks peerCounts : List Nat} {K : Nat}
    {st : WorkerPipeState} {w' : WorkerState} {stalled : Bool} {midSettle : List Nat}
    (h : WorkerPipeBaseInv ranks peerCounts K st)
    (hmid : ∀ u ∈ midSettle,
      (∀ s ∈ st.worker.sessions, s.uuid = u → s.ok = true → False) ∨
      WorkerPipe.pubIsOk st.windows u = true)
    (hp : WorkerState.pollWaitOpenCore st.worker stalled midSettle = some w') :
    WorkerPipeBaseInv ranks peerCounts K { st with worker := w' } := by
  unfold WorkerState.pollWaitOpenCore at hp
  dsimp only at hp
  generalize hss : (if stalled then st.worker.sessions.map applyDeadlineArm else st.worker.sessions) = ss at hp
  split at hp; · cases hp
  generalize hr : WorkerState.recordAllWaitOpen st.worker.chain ss
      (ss.filter fun s => s.done && !s.retired) = r at hp
  generalize hssMid : ((ss.map fun s => if s.done then { s with retired := true } else s).map
      (WorkerState.applyMidSettle midSettle)) = ssMid at hp
  generalize hr2 : (if stalled && !r.touched then
      sweepStalledChainWaitOpen r.chain (anyOpenSlot ssMid r.chain.subSessions)
        (ssMid.any fun s => !s.retired)
    else (r.chain, .notSwept)) = r2 at hp
  rcases r2 with ⟨c2, sweep⟩
  injection hp with hw'; subst hw'
  have hss_def := hss.symm
  have hss_w := ss_window_of_baseInv h hss_def
  have hss_pub := ss_ok_pub_of_baseInv h hss_def
  have hrec : ChainSlotsOk K r.chain ∧ r.done = r.log.length ∧ DoneLogOk K st.windows r.log := by
    rw [← hr]
    exact fold_record_ok WorkerState.recordStepWaitOpen
      (fun acc s hsl hd hl hsm hsd => by
        dsimp only [WorkerState.recordStepWaitOpen]
        cases hrt : recordTerminalWaitOpen acc.chain ss s with
        | mk c' term =>
          exact terminal_ok hsl hd hl hss_w hss_pub hsm hsd (Or.inr hrt.symm))
      (ss.filter fun s => s.done && !s.retired) { chain := st.worker.chain }
      (fun s hs => by
        have hm := List.mem_filter.mp hs; simp only [Bool.and_eq_true] at hm; exact ⟨hm.1, hm.2.1⟩)
      h.chain_slots rfl (fun _ hx => by cases hx)
  have hc2 : ChainSlotsOk K c2 := by
    by_cases hsw : (stalled && !r.touched) = true
    · simp only [hsw, ↓reduceIte] at hr2
      have hc2_eq : c2 = (sweepStalledChainWaitOpen r.chain (anyOpenSlot ssMid r.chain.subSessions)
          (ssMid.any fun s => !s.retired)).1 :=
        (congrArg Prod.fst hr2).symm
      rw [hc2_eq]; exact sweepStalledChainWaitOpen_slots hrec.1
    · simp only [hsw, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at hr2
      rw [← hr2.1]; exact hrec.1
  subst hssMid
  exact workerPipe_poll_post_baseInv h hmid hss_def hrec hc2

private theorem workerPipe_nonPoll_baseInv {ranks peerCounts : List Nat} {K : Nat}
    {g : WorkerState.Guards} {st st' : WorkerPipeState} {ev : WorkerPipeEv}
    (h : WorkerPipeBaseInv ranks peerCounts K st)
    (hstep : WorkerPipe.step (WorkerState.stepG g) st ev = some st')
    (hnotPoll : match ev with | .poll _ | .pollMidSettle _ _ => False | _ => True) :
    WorkerPipeBaseInv ranks peerCounts K st' := by
  cases ev with
  | poll _ | pollMidSettle _ _ => exact hnotPoll.elim
  | registerWindow i =>
    simp only [WorkerPipe.step, Option.map_eq_some_iff] at hstep
    obtain ⟨w', hw', rfl⟩ := hstep
    dsimp only [WorkerState.stepG] at hw'
    split at hw'; · cases hw'
    split at hw'; · cases hw'
    rename_i hidx
    split at hw'; · cases hw'
    split at hw'; · cases hw'
    injection hw' with hw''; subst hw''
    have hiK : i < K := by
      have : i < max 1 st.windows.length := Nat.lt_of_not_ge (by simpa using hidx)
      rw [h.len_eq] at this; have := h.k_pos; omega
    refine ⟨h.k_pos, h.valid, h.len_eq, h.wins_inv, ?_, ?_, ?_, h.done_reports_log, h.done_log_pub⟩
    · intro s hs
      rcases List.mem_append.mp hs with hs | hs
      · exact h.sess_window s hs
      · simp only [List.mem_singleton] at hs; subst hs; exact ⟨rfl, hiK, h.len_eq⟩
    · intro s hs hd hok
      rcases List.mem_append.mp hs with hs | hs
      · exact h.sess_ok_pub s hs hd hok
      · simp only [List.mem_singleton] at hs; subst hs; cases hd
    · rw [h.len_eq]; exact noteSubPlanRegistered_chainSlots hiK h.chain_slots
  | beginOp i =>
    simp only [WorkerPipe.step, Option.map_eq_some_iff] at hstep
    obtain ⟨w', hw', rfl⟩ := hstep
    dsimp only [WorkerState.stepG] at hw'
    split at hw'; · cases hw'
    injection hw' with hw''; subst hw''
    refine ⟨h.k_pos, h.valid, h.len_eq, h.wins_inv, ?_, ?_, h.chain_slots,
      h.done_reports_log, h.done_log_pub⟩
    · intro s' hs'; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
      have := h.sess_window s hs
      by_cases hu : s.uuid = i
      · simp only [hu, beq_self_eq_true, ↓reduceIte]; exact ⟨by rw [← hu]; exact this.1, this.2.1, this.2.2⟩
      · simp only [beq_false_of_ne hu, Bool.false_eq_true, ↓reduceIte]; exact this
    · intro s' hs' hd hok; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
      by_cases hu : s.uuid = i
      · simp only [hu, beq_self_eq_true, ↓reduceIte] at hd hok ⊢
        exact h.sess_ok_pub s hs hd hok
      · simp only [beq_false_of_ne hu, Bool.false_eq_true, ↓reduceIte] at hd hok ⊢
        exact h.sess_ok_pub s hs hd hok
  | latchDrain i ok =>
    simp only [WorkerPipe.step, Option.map_eq_some_iff] at hstep
    obtain ⟨w', hw', rfl⟩ := hstep
    dsimp only [WorkerState.stepG] at hw'
    split at hw'; · cases hw'
    injection hw' with hw''; subst hw''
    refine ⟨h.k_pos, h.valid, h.len_eq, h.wins_inv, ?_, ?_, h.chain_slots,
      h.done_reports_log, h.done_log_pub⟩
    · intro s' hs'; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
      have := h.sess_window s hs
      by_cases hu : s.uuid = i
      · simp only [hu, beq_self_eq_true, ↓reduceIte]; exact ⟨by rw [← hu]; exact this.1, this.2.1, this.2.2⟩
      · simp only [beq_false_of_ne hu, Bool.false_eq_true, ↓reduceIte]; exact this
    · intro s' hs' hd hok; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
      by_cases hu : s.uuid = i
      · simp only [hu, beq_self_eq_true, ↓reduceIte, Bool.and_eq_true] at hd hok ⊢
        exact h.sess_ok_pub s hs hd hok.1
      · simp only [beq_false_of_ne hu, Bool.false_eq_true, ↓reduceIte] at hd hok ⊢
        exact h.sess_ok_pub s hs hd hok
  | settleWindow i ok =>
    dsimp only [WorkerPipe.step] at hstep
    cases hget : st.windows[i]? with
    | none => rw [hget] at hstep; cases hstep
    | some p =>
      rw [hget] at hstep
      dsimp only at hstep
      split at hstep
      · rename_i hpub
        have hpub' : p.recv.published = some ok := by simpa using hpub
        obtain ⟨w', hw', rfl⟩ := Option.map_eq_some_iff.mp hstep
        dsimp only [WorkerState.stepG] at hw'
        split at hw'; · cases hw'
        injection hw' with hw''; subst hw''
        refine ⟨h.k_pos, h.valid, h.len_eq, h.wins_inv, ?_, ?_, h.chain_slots,
          h.done_reports_log, h.done_log_pub⟩
        · intro s' hs'; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
          have := h.sess_window s hs
          by_cases hu : s.uuid = i
          · simp only [hu, beq_self_eq_true, ↓reduceIte]; exact ⟨by rw [← hu]; exact this.1, this.2.1, this.2.2⟩
          · simp only [beq_false_of_ne hu, Bool.false_eq_true, ↓reduceIte]; exact this
        · intro s' hs' hd hok'; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hs'
          by_cases hu : s.uuid = i
          · simp only [hu, beq_self_eq_true, ↓reduceIte, Bool.and_eq_true] at hd hok' ⊢
            have hidx : s.index = i := (h.sess_window s hs).1.symm.trans hu
            exact ⟨p, by rw [hidx]; exact hget, hok'.2 ▸ hpub'⟩
          · simp only [beq_false_of_ne hu, Bool.false_eq_true, ↓reduceIte] at hd hok' ⊢
            exact h.sess_ok_pub s hs hd hok'
      · cases hstep
  | winStep i e =>
    dsimp only [WorkerPipe.step] at hstep
    cases hget : st.windows[i]? with
    | none => rw [hget] at hstep; cases hstep
    | some p =>
      rw [hget] at hstep
      obtain ⟨p', hp', hs'⟩ := Option.map_eq_some_iff.mp hstep
      have ⟨hpinv, hpn⟩ := h.wins_inv p (getElem?_mem hget)
      have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpinv hp'
      simp only [hwf, Bool.false_eq_true, ↓reduceIte] at hs'
      subst hs'
      have hkeep_pub : ∀ (j : Nat) (q : Pipeline) (b : Bool),
          st.windows[j]? = some q → q.recv.published = some b →
          ∃ q' : Pipeline, (st.windows.set i p')[j]? = some q' ∧ q'.recv.published = some b := by
        intro j q b hj hqb
        by_cases hji : j = i
        · subst hji; rw [hget, Option.some.injEq] at hj; subst hj
          exact ⟨p', List.getElem?_set_self (lt_length_of_getElem?_eq hget),
            pipeline_step_recv_published_eq_some hpinv hqb hp'⟩
        · exact ⟨q, by rw [List.getElem?_set_ne (Ne.symm hji), hj], hqb⟩
      refine ⟨h.k_pos, h.valid, by simpa using h.len_eq, ?_, h.sess_window, ?_,
        h.chain_slots, h.done_reports_log, ?_⟩
      · intro x hx
        rcases mem_set_cases hx with rfl | hx
        · exact ⟨Pipeline.step_inv hpinv hp', (Pipeline.step_numPools hp').trans hpn⟩
        · exact h.wins_inv x hx
      · intro s hs hd hok
        obtain ⟨q, hq, hqp⟩ := h.sess_ok_pub s hs hd hok
        exact hkeep_pub s.index q true hq hqp
      · intro e he
        obtain ⟨he1, he2⟩ := h.done_log_pub e he
        exact ⟨he1, fun j hj => by
          obtain ⟨q, hq, hqp⟩ := he2 j hj
          exact hkeep_pub j q true hq hqp⟩

private theorem parse_midOk {ws : List Pipeline} {ss : List SubSession} {midSettle : List Nat}
    (h : (midSettle.all fun u =>
      !ss.any (fun s => s.uuid == u && s.ok) || WorkerPipe.pubIsOk ws u) = true) :
    ∀ u ∈ midSettle,
      (∀ s ∈ ss, s.uuid = u → s.ok = true → False) ∨ WorkerPipe.pubIsOk ws u = true := by
  intro u hu
  have h1 := List.all_eq_true.mp h u hu
  simp only [Bool.or_eq_true, Bool.not_eq_true', List.any_eq_false, Bool.and_eq_true,
    beq_iff_eq, not_and] at h1
  rcases h1 with hno | hok
  · exact Or.inl fun s hs hsu hso => hno s hs hsu hso
  · exact Or.inr hok

private theorem workerPipe_step_worker_cases {wStep : WorkerState → WorkerEv → Option WorkerState}
    {st st' : WorkerPipeState} {ev : WorkerPipeEv}
    (hs : WorkerPipe.step wStep st ev = some st') :
    st'.worker = st.worker ∨ ∃ we, wStep st.worker we = some st'.worker := by
  cases ev with
  | registerWindow _ | beginOp _ | latchDrain _ _ | poll _ =>
    obtain ⟨_, hw, rfl⟩ := Option.map_eq_some_iff.mp hs; exact Or.inr ⟨_, hw⟩
  | settleWindow _ _ =>
    dsimp only [WorkerPipe.step] at hs
    split at hs
    · split at hs
      · obtain ⟨_, hw, rfl⟩ := Option.map_eq_some_iff.mp hs; exact Or.inr ⟨_, hw⟩
      · cases hs
    · cases hs
  | pollMidSettle _ _ =>
    dsimp only [WorkerPipe.step] at hs
    split at hs
    · obtain ⟨_, hw, rfl⟩ := Option.map_eq_some_iff.mp hs; exact Or.inr ⟨_, hw⟩
    · cases hs
  | winStep _ _ =>
    dsimp only [WorkerPipe.step] at hs
    split at hs; · cases hs
    obtain ⟨_, _, hs'⟩ := Option.map_eq_some_iff.mp hs
    split at hs' <;> (subst hs'; exact Or.inl rfl)

private theorem workerPipe_restricted_step_inv {ranks peerCounts : List Nat} {K : Nat}
    {st st' : WorkerPipeState} {ev : WorkerPipeEv}
    (h : WorkerPipeBaseInv ranks peerCounts K st ∧ WorkerInv st.worker)
    (hs : WorkerPipe.step WorkerState.stepRestricted st ev = some st') :
    WorkerPipeBaseInv ranks peerCounts K st' ∧ WorkerInv st'.worker := by
  have hwinv' : WorkerInv st'.worker := by
    rcases workerPipe_step_worker_cases hs with heq | ⟨_, hwe⟩
    · rw [heq]; exact h.2
    · exact step_preserves_workerInv h.2 hwe
  refine ⟨?_, hwinv'⟩
  cases ev with
  | poll stalled =>
    dsimp only [WorkerPipe.step] at hs
    obtain ⟨_, hw', rfl⟩ := Option.map_eq_some_iff.mp hs
    dsimp only [WorkerState.stepRestricted, WorkerState.stepG] at hw'
    exact workerPipe_poll_baseInv (midSettle := []) h.1 (fun _ hx => by cases hx) hw'
  | pollMidSettle stalled midSettle =>
    dsimp only [WorkerPipe.step] at hs
    split at hs
    · rename_i hmid
      obtain ⟨_, hw', rfl⟩ := Option.map_eq_some_iff.mp hs
      dsimp only [WorkerState.stepRestricted, WorkerState.stepG] at hw'
      split at hw'; · cases hw'
      exact workerPipe_poll_baseInv h.1 (parse_midOk hmid) hw'
    · cases hs
  | registerWindow _ | beginOp _ | latchDrain _ _ | settleWindow _ _ | winStep _ _ =>
    exact workerPipe_nonPoll_baseInv h.1 hs trivial

private theorem workerPipe_waitOpen_step_inv {ranks peerCounts : List Nat} {K : Nat}
    {st st' : WorkerPipeState} {ev : WorkerPipeEv}
    (h : WorkerPipeBaseInv ranks peerCounts K st ∧ WorkerWaitOpenInv st.worker)
    (hs : WorkerPipe.step WorkerState.stepSweepWaitsForOpen st ev = some st') :
    WorkerPipeBaseInv ranks peerCounts K st' ∧ WorkerWaitOpenInv st'.worker := by
  have hwinv' : WorkerWaitOpenInv st'.worker := by
    rcases workerPipe_step_worker_cases hs with heq | ⟨_, hwe⟩
    · rw [heq]; exact h.2
    · exact stepSweepWaitsForOpen_preserves_inv h.2 hwe
  refine ⟨?_, hwinv'⟩
  by_cases hp : match ev with | .poll _ | .pollMidSettle _ _ => True | _ => False
  · cases ev with
    | poll stalled =>
      dsimp only [WorkerPipe.step] at hs
      obtain ⟨_, hw', rfl⟩ := Option.map_eq_some_iff.mp hs
      dsimp only [WorkerState.stepSweepWaitsForOpen] at hw'
      exact workerPipe_pollWaitOpen_baseInv (midSettle := []) h.1 (fun _ hx => by cases hx) hw'
    | pollMidSettle stalled midSettle =>
      dsimp only [WorkerPipe.step] at hs
      split at hs
      · rename_i hmid
        obtain ⟨_, hw', rfl⟩ := Option.map_eq_some_iff.mp hs
        dsimp only [WorkerState.stepSweepWaitsForOpen] at hw'
        split at hw'; · cases hw'
        exact workerPipe_pollWaitOpen_baseInv h.1 (parse_midOk hmid) hw'
      · cases hs
    | registerWindow _ | beginOp _ | latchDrain _ _ | settleWindow _ _ | winStep _ _ =>
      cases hp
  · refine workerPipe_nonPoll_baseInv
      (g := { noDrainingOkAtSweep := false, noSettleBetweenRetireAndSweep := false })
      (ev := ev) h.1 ?_ ?_
    · cases ev <;> first | exact (hp trivial).elim | exact hs
    · cases ev <;> first | exact hp trivial | trivial

private theorem done_all_windows_good_of_baseInv_safe {ranks peerCounts : List Nat} {K : Nat}
    {st : WorkerPipeState} (hbase : WorkerPipeBaseInv ranks peerCounts K st)
    (hsafe : WorkerSafe st.worker) (hdone : 0 < st.worker.doneReports) :
    ∀ i < K, ∃ p, st.windows[i]? = some p ∧ p.recv.published = some true ∧
      p.dstHbm = Pipeline.good ranks.length ∧ Recv.poolOps p.recv.pools = 0 := by
  have hlen : 0 < st.worker.doneLog.length := hbase.done_reports_log ▸ hdone
  cases hlog : st.worker.doneLog with
  | nil => rw [hlog] at hlen; cases hlen
  | cons e rest =>
    have he_mem : e ∈ st.worker.doneLog := by rw [hlog]; exact List.mem_cons_self
    have ⟨hnodup, hlt, hge⟩ := hsafe.doneAfterAll e he_mem
    have ⟨he1, hpub⟩ := hbase.done_log_pub e he_mem
    intro i hi
    have hi_mem : i ∈ e.2 :=
      mem_of_nodup_lt_length_ge hnodup (by simpa [he1] using hlt) (he1 ▸ hge) i hi
    obtain ⟨p, hp, hpr⟩ := hpub i hi_mem
    have ⟨hpinv, hpn⟩ := hbase.wins_inv p (getElem?_mem hp)
    have hps := Pipeline.inv_safe hpinv
    exact ⟨p, hp, hpr, hpn ▸ hps.1 hpr, hps.2.2.1 (by simp [hpr])⟩

private theorem workerPipe_step_quiet {ranks peerCounts : List Nat} {K i : Nat}
    {wStep : WorkerState → WorkerEv → Option WorkerState}
    {st st' : WorkerPipeState} {ev : WorkerPipeEv} {p : Pipeline}
    (hinv : WorkerPipeBaseInv ranks peerCounts K st)
    (hs : WorkerPipe.step wStep st ev = some st')
    (hp : st.windows[i]? = some p) (hpub : p.recv.published = some true) :
    ∃ p', st'.windows[i]? = some p' ∧ p'.dstHbm = p.dstHbm ∧ p'.recv.published = some true := by
  cases ev with
  | winStep j e =>
    dsimp only [WorkerPipe.step] at hs
    cases hget : st.windows[j]? with
    | none => rw [hget] at hs; cases hs
    | some pj =>
      rw [hget] at hs
      obtain ⟨pj', hpj', hs'⟩ := Option.map_eq_some_iff.mp hs
      have ⟨hpjinv, _⟩ := hinv.wins_inv pj (getElem?_mem hget)
      have hwf := Pipeline.not_isRecycleEv_and_wroteReleased_eq_false hpjinv hpj'
      simp only [hwf, Bool.false_eq_true, ↓reduceIte] at hs'
      subst hs'
      by_cases hji : j = i
      · subst hji; rw [hp, Option.some.injEq] at hget; subst hget
        have hq := Pipeline.dstHbm_quiet hpjinv (by simp [hpub]) hpj'
        exact ⟨pj', List.getElem?_set_self (lt_length_of_getElem?_eq hp),
          hq.1, hq.2.1.trans hpub⟩
      · exact ⟨p, by rw [List.getElem?_set_ne hji, hp], rfl, hpub⟩
  | registerWindow _ | beginOp _ | latchDrain _ _ | poll _ =>
    obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨p, hp, rfl, hpub⟩
  | settleWindow _ _ =>
    dsimp only [WorkerPipe.step] at hs
    split at hs
    · split at hs
      · obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨p, hp, rfl, hpub⟩
      · cases hs
    · cases hs
  | pollMidSettle _ _ =>
    dsimp only [WorkerPipe.step] at hs
    split at hs
    · obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hs; exact ⟨p, hp, rfl, hpub⟩
    · cases hs

private theorem workerPipe_runFrom_quiet {ranks peerCounts : List Nat} {K i : Nat}
    {wStep : WorkerState → WorkerEv → Option WorkerState} {P : WorkerPipeState → Prop}
    (hbase : ∀ {st}, P st → WorkerPipeBaseInv ranks peerCounts K st)
    (hstep_inv : ∀ {st st' ev}, P st → WorkerPipe.step wStep st ev = some st' → P st') :
    ∀ (evs : List WorkerPipeEv) {st st' : WorkerPipeState} {p : Pipeline},
      P st → st.windows[i]? = some p → p.recv.published = some true →
      evs.foldlM (WorkerPipe.step wStep) st = some st' →
      ∃ p', st'.windows[i]? = some p' ∧ p'.dstHbm = p.dstHbm
  | [], _, _, p, _, hp, _, hr => by simp at hr; subst hr; exact ⟨p, hp, rfl⟩
  | ev :: evs, st, st', p, hinv, hp, hpub, hr => by
    simp only [List.foldlM_cons] at hr
    cases hs : WorkerPipe.step wStep st ev with
    | none => simp [hs] at hr
    | some st₁ =>
      simp only [hs] at hr
      obtain ⟨p₁, hp₁, hd₁, hpub₁⟩ := workerPipe_step_quiet (hbase hinv) hs hp hpub
      obtain ⟨p', hp', hd'⟩ :=
        workerPipe_runFrom_quiet hbase hstep_inv evs (hstep_inv hinv hs) hp₁ hpub₁ hr
      exact ⟨p', hp', hd'.trans hd₁⟩

private theorem workerPipe_restricted_reachable_inv {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : WorkerPipeState}
    (hr : (WorkerPipe.sysRestricted K ranks peerCounts startArmed).Reachable st) :
    WorkerPipeBaseInv ranks peerCounts K st ∧ WorkerInv st.worker :=
  (WorkerPipe.sysRestricted K ranks peerCounts startArmed).reachable_induction
    ⟨workerPipeBaseInv_init hK hvalid, init_workerInv⟩
    (fun _ _ _ hi hs => workerPipe_restricted_step_inv hi hs) hr

private theorem workerPipe_waitOpen_reachable_inv {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : WorkerPipeState}
    (hr : (WorkerPipe.sysWaitOpen K ranks peerCounts startArmed).Reachable st) :
    WorkerPipeBaseInv ranks peerCounts K st ∧ WorkerWaitOpenInv st.worker :=
  (WorkerPipe.sysWaitOpen K ranks peerCounts startArmed).reachable_induction
    ⟨workerPipeBaseInv_init hK hvalid, init_workerWaitOpenInv⟩
    (fun _ _ _ hi hs => workerPipe_waitOpen_step_inv hi hs) hr

/-- **Restricted shipping worker (`sysRestricted`, under A5b/A5c):** once the
worker reports `done`, every window `i < K` published `some true`, holds
`Pipeline.good ranks.length`, and has zero active H2D ops. -/
theorem workerPipe_restricted_done_all_windows_good {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : WorkerPipeState}
    (hr : (WorkerPipe.sysRestricted K ranks peerCounts startArmed).Reachable st)
    (hdone : 0 < st.worker.doneReports) :
    ∀ i < K, ∃ p, st.windows[i]? = some p ∧ p.recv.published = some true ∧
      p.dstHbm = Pipeline.good ranks.length ∧ Recv.poolOps p.recv.pools = 0 := by
  have ⟨hb, hw⟩ := workerPipe_restricted_reachable_inv hK hvalid hr
  exact done_all_windows_good_of_baseInv_safe hb hw.toSafe hdone

/-- **Alternative sweep (`sysWaitOpen`, without A5b/A5c):** once the worker
reports `done`, every window `i < K` published `some true`, holds
`Pipeline.good ranks.length`, and has zero active H2D ops. -/
theorem workerPipe_waitOpen_done_all_windows_good {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st : WorkerPipeState}
    (hr : (WorkerPipe.sysWaitOpen K ranks peerCounts startArmed).Reachable st)
    (hdone : 0 < st.worker.doneReports) :
    ∀ i < K, ∃ p, st.windows[i]? = some p ∧ p.recv.published = some true ∧
      p.dstHbm = Pipeline.good ranks.length ∧ Recv.poolOps p.recv.pools = 0 := by
  have ⟨hb, hw⟩ := workerPipe_waitOpen_reachable_inv hK hvalid hr
  exact done_all_windows_good_of_baseInv_safe hb hw.safe hdone

/-- **Restricted shipping worker attention persistence:** once `done` is reported,
every window `i < K` keeps `Pipeline.good ranks.length` across all subsequent
transitions. -/
theorem workerPipe_restricted_attention_safe {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st st' : WorkerPipeState}
    (hr : (WorkerPipe.sysRestricted K ranks peerCounts startArmed).Reachable st)
    (hdone : 0 < st.worker.doneReports)
    (evs : List WorkerPipeEv)
    (hrun : (WorkerPipe.sysRestricted K ranks peerCounts startArmed).runFrom st evs = some st') :
    ∀ i < K, ∃ p', st'.windows[i]? = some p' ∧ p'.dstHbm = Pipeline.good ranks.length := by
  have ⟨hb, hw⟩ := workerPipe_restricted_reachable_inv hK hvalid hr
  intro i hi
  obtain ⟨p, hp, hpr, hd, _⟩ := done_all_windows_good_of_baseInv_safe hb hw.toSafe hdone i hi
  obtain ⟨p', hp', hd'⟩ := workerPipe_runFrom_quiet
    (fun h => h.1) workerPipe_restricted_step_inv evs ⟨hb, hw⟩ hp hpr hrun
  exact ⟨p', hp', hd'.trans hd⟩

/-- **Alternative sweep attention persistence:** once `done` is reported under
`sysWaitOpen`, every window `i < K` keeps `Pipeline.good ranks.length` across
all subsequent transitions. -/
theorem workerPipe_waitOpen_attention_safe {K : Nat} {ranks peerCounts : List Nat}
    {startArmed : Bool} (hK : 0 < K) (hvalid : Pipeline.validConfig ranks peerCounts = true)
    {st st' : WorkerPipeState}
    (hr : (WorkerPipe.sysWaitOpen K ranks peerCounts startArmed).Reachable st)
    (hdone : 0 < st.worker.doneReports)
    (evs : List WorkerPipeEv)
    (hrun : (WorkerPipe.sysWaitOpen K ranks peerCounts startArmed).runFrom st evs = some st') :
    ∀ i < K, ∃ p', st'.windows[i]? = some p' ∧ p'.dstHbm = Pipeline.good ranks.length := by
  have ⟨hb, hw⟩ := workerPipe_waitOpen_reachable_inv hK hvalid hr
  intro i hi
  obtain ⟨p, hp, hpr, hd, _⟩ := done_all_windows_good_of_baseInv_safe hb hw.safe hdone i hi
  obtain ⟨p', hp', hd'⟩ := workerPipe_runFrom_quiet
    (fun h => h.1) workerPipe_waitOpen_step_inv evs ⟨hb, hw⟩ hp hpr hrun
  exact ⟨p', hp', hd'.trans hd⟩

end TpuSyncVerify.Transfer.Reshard.ControlPipeline

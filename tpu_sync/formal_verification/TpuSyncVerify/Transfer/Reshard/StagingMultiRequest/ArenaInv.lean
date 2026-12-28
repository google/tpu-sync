import TpuSyncVerify.Transfer.Reshard.PoolStaging

/-! # `StagingMultiRequest.ArenaInv`: inductive preservation of `PoolStaging.ArenaInv`

Part of `TpuSyncVerify.Transfer.Reshard.StagingMultiRequest`; the module docstring
and source map live in `StagingMultiRequest.lean`. -/

namespace TpuSyncVerify.Transfer.Reshard.StagingMultiRequest

open TpuSyncVerify
open TpuSyncVerify.Transfer.Reshard
open TpuSyncVerify.Transfer.Reshard.PoolStaging

/-! ## Elementary list and `Nodup` helpers -/

private theorem mem_drop_append_take {α : Type} {l : List α} {k : Nat} {x : α} :
    x ∈ l.drop k ++ l.take k ↔ x ∈ l := by
  rw [List.mem_append, or_comm, ← List.mem_append, List.take_append_drop]

private theorem nodup_drop_append_take {α : Type} {l : List α} {k : Nat}
    (hn : l.Nodup) : (l.drop k ++ l.take k).Nodup := by
  rw [← List.take_append_drop k l] at hn
  obtain ⟨ht, hd, hdisj⟩ := List.nodup_append.mp hn
  exact List.nodup_append.mpr ⟨hd, ht, fun a ha b hb heq => hdisj b hb a ha heq.symm⟩

private theorem nodup_replace_prefix {α : Type} {p q rest : List α}
    (hn : (p ++ rest).Nodup) (hq : q.Nodup) (hmem : ∀ x, x ∈ q ↔ x ∈ p) :
    (q ++ rest).Nodup := by
  obtain ⟨_, hrest, hdisj⟩ := List.nodup_append.mp hn
  exact List.nodup_append.mpr
    ⟨hq, hrest, fun x hx y hy heq => hdisj x ((hmem x).mp hx) y hy heq⟩

private theorem flatSlots_append (xs ys : List (Nat × Lease)) :
    ((xs ++ ys).map (fun p => p.2.slots)).flatten =
      (xs.map (fun p => p.2.slots)).flatten ++ (ys.map (fun p => p.2.slots)).flatten := by
  simp [List.map_append, List.flatten_append]

private theorem leasedSlotCount_append (xs ys : List (Nat × Lease)) :
    leasedSlotCount (xs ++ ys) = leasedSlotCount xs + leasedSlotCount ys := by
  simp [leasedSlotCount, List.map_append, List.sum_append]

private theorem flatSlots_nodup_rearrange (free : List Nat) (before after : List (Nat × Lease))
    (u : Nat) (l : Lease) :
    (free ++ ((before ++ [(u, l)] ++ after).map (fun p => p.2.slots)).flatten).Nodup ↔
    ((free ++ l.slots) ++
      ((before.map (fun p => p.2.slots)).flatten ++
       (after.map (fun p => p.2.slots)).flatten)).Nodup := by
  have hrhs : ((before ++ [(u, l)] ++ after).map (fun p => p.2.slots)).flatten =
      (before.map (fun p => p.2.slots)).flatten ++
      (l.slots ++ (after.map (fun p => p.2.slots)).flatten) := by
    simp [List.append_assoc]
  rw [hrhs]
  constructor
  · intro hn
    obtain ⟨hf, hrest, hdf⟩ := List.nodup_append.mp hn
    obtain ⟨hb, hla, hdb⟩ := List.nodup_append.mp hrest
    obtain ⟨hl, ha, hdl⟩ := List.nodup_append.mp hla
    refine List.nodup_append.mpr ⟨?_, ?_, ?_⟩
    · exact List.nodup_append.mpr ⟨hf, hl, fun x hx y hy h =>
        hdf x hx y (List.mem_append_right _ (List.mem_append_left _ hy)) h⟩
    · exact List.nodup_append.mpr ⟨hb, ha, fun x hx y hy h =>
        hdb x hx y (List.mem_append_right _ hy) h⟩
    · intro x hx y hy h
      rcases List.mem_append.mp hx with hxf | hxl <;>
        rcases List.mem_append.mp hy with hyb | hya
      · exact hdf x hxf y (List.mem_append_left _ hyb) h
      · exact hdf x hxf y (List.mem_append_right _ (List.mem_append_right _ hya)) h
      · exact hdb y hyb x (List.mem_append_left _ hxl) h.symm
      · exact hdl x hxl y hya h
  · intro hn
    obtain ⟨hfl, hba, hdfl⟩ := List.nodup_append.mp hn
    obtain ⟨hf, hl, hdf_l⟩ := List.nodup_append.mp hfl
    obtain ⟨hb, ha, hdb_a⟩ := List.nodup_append.mp hba
    refine List.nodup_append.mpr ⟨hf, ?_, ?_⟩
    · refine List.nodup_append.mpr ⟨hb, List.nodup_append.mpr ⟨hl, ha, fun x hx y hy h =>
        hdfl x (List.mem_append_right _ hx) y (List.mem_append_right _ hy) h⟩, ?_⟩
      intro x hx y hy h
      rcases List.mem_append.mp hy with hyl | hya
      · exact hdfl y (List.mem_append_right _ hyl) x (List.mem_append_left _ hx) h.symm
      · exact hdb_a x hx y hya h
    · intro x hx y hy h
      rcases List.mem_append.mp hy with hyb | hyla
      · exact hdfl x (List.mem_append_left _ hx) y (List.mem_append_left _ hyb) h
      · rcases List.mem_append.mp hyla with hyl | hya
        · exact hdf_l x hx y hyl h
        · exact hdfl x (List.mem_append_left _ hx) y (List.mem_append_right _ hya) h

/-! ## `allocateMissing` well-formedness, conservation, and `Nodup` -/

theorem allocateMissing_leaseWf :
    ∀ {missing free free' : List Nat} {base lease' : Lease},
      LeaseWf base →
      allocateMissing missing free base = some (free', lease') →
      LeaseWf lease'
  | [], _, _, _, _, hwf, halloc => by
    simp only [allocateMissing, Option.some.injEq, Prod.mk.injEq] at halloc
    rcases halloc with ⟨_, rfl⟩; exact hwf
  | _ :: _, [], _, _, _, _, halloc => by simp [allocateMissing] at halloc
  | m :: ms, s :: rest, _, _, base, hwf, halloc => by
    simp only [allocateMissing] at halloc
    refine allocateMissing_leaseWf ?_ halloc
    intro b t hmem
    simp only [List.mem_append, List.mem_singleton] at hmem ⊢
    rcases hmem with hmem | hpair
    · exact Or.inl (hwf b t hmem)
    · cases hpair; exact Or.inr rfl

theorem allocateMissing_len_le :
    ∀ {missing free free' : List Nat} {base lease' : Lease},
      allocateMissing missing free base = some (free', lease') →
      missing.length ≤ free.length
  | [], _, _, _, _, _ => Nat.zero_le _
  | _ :: _, [], _, _, _, h => by simp [allocateMissing] at h
  | _ :: ms, _ :: rest, _, _, _, h => by
    simp only [allocateMissing] at h
    exact Nat.succ_le_succ (allocateMissing_len_le h)

theorem allocateMissing_props {missing free free' : List Nat} {base lease' : Lease}
    (halloc : allocateMissing missing free base = some (free', lease')) :
    free'.length + lease'.slots.length = free.length + base.slots.length ∧
    (∀ x, x ∈ free' ++ lease'.slots ↔ x ∈ free ++ base.slots) ∧
    ((free ++ base.slots).Nodup → (free' ++ lease'.slots).Nodup) := by
  have hle := allocateMissing_len_le halloc
  obtain ⟨f₂, l₂, halloc₂, hsum, hperm⟩ := allocateMissing_slot_sum missing free base hle
  rw [halloc] at halloc₂
  injection halloc₂ with hpair
  injection hpair with hf hl
  subst hf hl
  have hiff : ∀ x, x ∈ free' ++ lease'.slots ↔ x ∈ free ++ base.slots := by
    intro x; rw [hperm]
    have hrot := @mem_drop_append_take Nat free missing.length x
    simp only [List.mem_append] at hrot ⊢
    constructor
    · intro hx; rcases hx with (hd | hb) | ht
      · exact Or.inl (hrot.mp (Or.inl hd))
      · exact Or.inr hb
      · exact Or.inl (hrot.mp (Or.inr ht))
    · intro hx; rcases hx with hf' | hb
      · rcases hrot.mpr hf' with hd | ht
        · exact Or.inl (Or.inl hd)
        · exact Or.inr ht
      · exact Or.inl (Or.inr hb)
  refine ⟨hsum, hiff, fun hn => ?_⟩
  rw [hperm]
  obtain ⟨hf_nd, hb_nd, hdf⟩ := List.nodup_append.mp hn
  have hdt := nodup_drop_append_take (k := missing.length) hf_nd
  obtain ⟨hd_nd, ht_nd, hddt⟩ := List.nodup_append.mp hdt
  refine List.nodup_append.mpr ⟨?_, ht_nd, ?_⟩
  · exact List.nodup_append.mpr ⟨hd_nd, hb_nd, fun x hx y hy h =>
      hdf x (mem_drop_append_take.mp (List.mem_append_left _ hx)) y hy h⟩
  · intro x hx y hy h
    rcases List.mem_append.mp hx with hxd | hxb
    · exact hddt x hxd y hy h
    · exact hdf y (mem_drop_append_take.mp (List.mem_append_right _ hy)) x hxb h.symm

/-! ## Lease-table lookup and split helpers -/

theorem lookupLease_none_not_mem {leases : List (Nat × Lease)} {uuid : Nat}
    (h : (leases.find? (fun p => p.1 == uuid)).map Prod.snd = none) :
    uuid ∉ leases.map Prod.fst := by
  intro hmem
  obtain ⟨⟨u, l⟩, hul, hu⟩ := List.mem_map.mp hmem
  dsimp at hu; subst hu
  cases hf : leases.find? (fun p => p.1 == u) with
  | none =>
    have := List.find?_eq_none.mp hf (u, l) hul
    simp at this
  | some p => simp [hf] at h

theorem upsertLease_of_not_mem {leases : List (Nat × Lease)} {uuid : Nat} {l : Lease}
    (h : uuid ∉ leases.map Prod.fst) :
    upsertLease leases uuid l = leases ++ [(uuid, l)] := by
  induction leases with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨u, old⟩
    simp only [List.map_cons, List.mem_cons, not_or] at h
    have hne : u ≠ uuid := fun heq => h.1 heq.symm
    simp [upsertLease, hne, ih h.2]

theorem leases_split_of_lookup {leases : List (Nat × Lease)} {uuid : Nat} {l : Lease}
    (hn : (leases.map Prod.fst).Nodup)
    (h : (leases.find? (fun p => p.1 == uuid)).map Prod.snd = some l) :
    ∃ before after,
      leases = before ++ [(uuid, l)] ++ after ∧
      uuid ∉ before.map Prod.fst ∧
      uuid ∉ after.map Prod.fst := by
  induction leases with
  | nil => simp at h
  | cons hd tl ih =>
    rcases hd with ⟨u, old⟩
    simp only [List.map_cons, List.nodup_cons] at hn
    obtain ⟨hnu, hntl⟩ := hn
    by_cases hu : u = uuid
    · subst hu
      simp only [List.find?_cons, beq_self_eq_true, Option.map_some, Option.some.injEq] at h
      subst h
      exact ⟨[], tl, rfl, by simp, hnu⟩
    · have hbeq : (u == uuid) = false := beq_eq_false_iff_ne.mpr hu
      simp only [List.find?_cons, hbeq] at h
      obtain ⟨before, after, hsplit, hnb, hna⟩ := ih hntl h
      refine ⟨(u, old) :: before, after, by simp [hsplit], ?_, hna⟩
      simp [Ne.symm hu, hnb]

theorem upsertLease_split {before after : List (Nat × Lease)} {uuid : Nat}
    {l l' : Lease} (hnb : uuid ∉ before.map Prod.fst) :
    upsertLease (before ++ [(uuid, l)] ++ after) uuid l' =
      before ++ [(uuid, l')] ++ after := by
  induction before with
  | nil => simp [upsertLease]
  | cons hd tl ih =>
    rcases hd with ⟨u, old⟩
    simp only [List.map_cons, List.mem_cons, not_or] at hnb
    have hne : u ≠ uuid := fun heq => hnb.1 heq.symm
    simp only [List.cons_append, upsertLease, hne, ↓reduceIte, ih hnb.2]

theorem filter_ne_split {before after : List (Nat × Lease)} {uuid : Nat} {l : Lease}
    (hnb : uuid ∉ before.map Prod.fst) (hna : uuid ∉ after.map Prod.fst) :
    (before ++ [(uuid, l)] ++ after).filter (fun p => p.1 != uuid) = before ++ after := by
  have hkeep : ∀ xs : List (Nat × Lease), uuid ∉ xs.map Prod.fst →
      xs.filter (fun p => p.1 != uuid) = xs := by
    intro xs hxs
    apply List.filter_eq_self.mpr
    intro ⟨u, _⟩ hm
    exact bne_iff_ne.mpr fun heq => hxs (List.mem_map.mpr ⟨(u, _), hm, heq⟩)
  simp only [List.filter_append, List.filter_cons, List.filter_nil, bne_self_eq_false,
    Bool.false_eq_true, ↓reduceIte, List.append_nil, hkeep before hnb, hkeep after hna]

/-! ## Main preservation theorems for `ArenaInv` -/

theorem arena_acquireLease_inv {a a' : Arena} {uuid : Nat} {blocks : List Nat}
    (h : ArenaInv a) (hacq : a.acquireLease uuid blocks = some a') :
    ArenaInv a' ∧ a'.numSlots = a.numSlots := by
  dsimp only [Arena.acquireLease] at hacq
  split at hacq
  · injection hacq with heq; subst heq; exact ⟨h, rfl⟩
  · split at hacq
    · cases hacq
    · cases halloc : allocateMissing (missingBlocks (a.lookupLease uuid) blocks)
          a.freeSlots ((a.lookupLease uuid).getD ⟨[], []⟩) with
      | none => simp [halloc] at hacq
      | some pair =>
        rcases pair with ⟨free', lease'⟩
        simp only [halloc, Option.some.injEq] at hacq
        subst hacq
        obtain ⟨hsum, _, hnd_step⟩ := allocateMissing_props halloc
        refine ⟨?_, rfl⟩
        cases hcur : a.lookupLease uuid with
        | none =>
          have hnot : uuid ∉ a.leases.map Prod.fst := lookupLease_none_not_mem hcur
          have hup := upsertLease_of_not_mem (l := lease') hnot
          have hwf_base : LeaseWf ⟨[], []⟩ := fun _ _ hm => by cases hm
          have hwf' := allocateMissing_leaseWf hwf_base (by simpa [hcur] using halloc)
          have hsum' : free'.length + lease'.slots.length = a.freeSlots.length := by
            simpa [hcur] using hsum
          refine ⟨?_, ?_, ?_, ?_⟩
          · dsimp only [Arena.totalSlots]
            rw [hup, leasedSlotCount_append]
            have hcons := h.conservation
            simp only [Arena.totalSlots, leasedSlotCount, List.map_cons, List.map_nil,
              List.sum_cons, List.sum_nil, Nat.add_zero] at hcons ⊢
            omega
          · have hnd_orig := h.nodupSlots
            dsimp only [Arena.allSlots] at hnd_orig ⊢
            rw [hup, flatSlots_append]
            simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil,
              List.append_nil]
            have hfl_nd : (a.freeSlots ++ ([] : List Nat)).Nodup := by
              simpa using (List.nodup_append.mp hnd_orig).1
            have hnd' := hnd_step (by simpa [hcur] using hfl_nd)
            have hiff : ∀ x, x ∈ free' ++ lease'.slots ↔ x ∈ a.freeSlots := by
              intro x
              simpa [hcur] using (allocateMissing_props halloc).2.1 x
            have hnd_swap : (free' ++ ((a.leases.map (fun p => p.2.slots)).flatten ++
                lease'.slots)).Nodup := by
              have hbase := nodup_replace_prefix hnd_orig hnd' hiff
              obtain ⟨h1, h2, hd⟩ := List.nodup_append.mp hbase
              obtain ⟨hf', hl', hfl'⟩ := List.nodup_append.mp h1
              exact List.nodup_append.mpr ⟨hf',
                List.nodup_append.mpr ⟨h2, hl', fun x hx y hy heq =>
                  hd y (List.mem_append_right _ hy) x hx heq.symm⟩,
                fun x hx y hy heq => by
                  rcases List.mem_append.mp hy with hy1 | hy2
                  · exact hd x (List.mem_append_left _ hx) y hy1 heq
                  · exact hfl' x hx y hy2 heq⟩
            exact hnd_swap
          · rw [hup, List.map_append, List.map_cons, List.map_nil]
            exact List.nodup_append.mpr
              ⟨h.nodupUuids, by simp,
               fun x hx y hy heq => hnot (by
                 simp only [List.mem_singleton] at hy; subst hy heq; exact hx)⟩
          · intro u l hm
            rw [hup, List.mem_append, List.mem_singleton] at hm
            rcases hm with hm | hm
            · exact h.leasesWf u l hm
            · cases hm; exact hwf'
        | some old =>
          obtain ⟨before, after, hsplit, hnb, hna⟩ :=
            leases_split_of_lookup h.nodupUuids hcur
          have hup : upsertLease a.leases uuid lease' = before ++ [(uuid, lease')] ++ after := by
            rw [hsplit]; exact upsertLease_split hnb
          have hwf_old := h.leasesWf uuid old (lookupLease_mem hcur)
          have hwf' := allocateMissing_leaseWf hwf_old (by simpa [hcur] using halloc)
          have hsum' : free'.length + lease'.slots.length = a.freeSlots.length + old.slots.length := by
            simpa [hcur] using hsum
          refine ⟨?_, ?_, ?_, ?_⟩
          · dsimp only [Arena.totalSlots]
            rw [hup]
            have hcons := h.conservation
            dsimp only [Arena.totalSlots] at hcons
            rw [hsplit] at hcons
            simp only [leasedSlotCount, List.map_append, List.map_cons, List.map_nil,
              List.sum_append, List.sum_cons, List.sum_nil, Nat.add_zero] at hcons ⊢
            omega
          · have hnd_orig := h.nodupSlots
            dsimp only [Arena.allSlots] at hnd_orig ⊢
            rw [hsplit] at hnd_orig
            rw [hup, flatSlots_nodup_rearrange]
            rw [flatSlots_nodup_rearrange] at hnd_orig
            have hnd_old : (a.freeSlots ++ old.slots).Nodup := (List.nodup_append.mp hnd_orig).1
            have hnd' := hnd_step (by simpa [hcur] using hnd_old)
            have hiff : ∀ x, x ∈ free' ++ lease'.slots ↔ x ∈ a.freeSlots ++ old.slots := by
              intro x; simpa [hcur] using (allocateMissing_props halloc).2.1 x
            exact nodup_replace_prefix hnd_orig hnd' hiff
          · rw [hup]
            have hn := h.nodupUuids
            rw [hsplit] at hn
            simpa [List.map_append, List.map_cons, List.map_nil] using hn
          · intro u l hm
            rw [hup] at hm
            simp only [List.mem_append, List.mem_singleton] at hm
            rcases hm with (hm | hm) | hm
            · exact h.leasesWf u l (by rw [hsplit]; simp [hm])
            · cases hm; exact hwf'
            · exact h.leasesWf u l (by rw [hsplit]; simp [hm])

private theorem reverse_nodup {α : Type} : ∀ {l : List α}, l.Nodup → l.reverse.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, hn => by
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp hn
    rw [List.reverse_cons]
    exact List.nodup_append.mpr
      ⟨reverse_nodup hxs, by simp, fun a ha b hb heq => by
        simp only [List.mem_singleton] at hb; subst hb heq
        exact hx (List.mem_reverse.mp ha)⟩

theorem arena_releaseLease_inv (a : Arena) (uuid : Nat) (h : ArenaInv a) :
    ArenaInv (a.releaseLease uuid) ∧ (a.releaseLease uuid).numSlots = a.numSlots := by
  unfold Arena.releaseLease
  cases hcur : a.lookupLease uuid with
  | none => exact ⟨h, rfl⟩
  | some l =>
    obtain ⟨before, after, hsplit, hnb, hna⟩ :=
      leases_split_of_lookup h.nodupUuids hcur
    have hflt := filter_ne_split (l := l) hnb hna
    rw [← hsplit] at hflt
    refine ⟨⟨?_, ?_, ?_, ?_⟩, rfl⟩
    · dsimp only [Arena.totalSlots]
      rw [hflt]
      have hcons := h.conservation
      dsimp only [Arena.totalSlots] at hcons
      rw [hsplit] at hcons
      simp only [List.length_append, List.length_reverse, leasedSlotCount, List.map_append,
        List.map_cons, List.map_nil, List.sum_append, List.sum_cons, List.sum_nil,
        Nat.add_zero] at hcons ⊢
      omega
    · have hnd_orig := h.nodupSlots
      dsimp only [Arena.allSlots] at hnd_orig ⊢
      rw [hsplit, flatSlots_nodup_rearrange] at hnd_orig
      rw [hflt, flatSlots_append]
      obtain ⟨hfl, hba, hd⟩ := List.nodup_append.mp hnd_orig
      have hrev : (l.slots.reverse ++ a.freeSlots).Nodup := by
        obtain ⟨hf, hl, hdf⟩ := List.nodup_append.mp hfl
        exact List.nodup_append.mpr ⟨reverse_nodup hl, hf,
          fun x hx y hy heq => hdf y hy x (List.mem_reverse.mp hx) heq.symm⟩
      exact nodup_replace_prefix hnd_orig hrev (fun x => by simp [or_comm])
    · rw [hflt]
      have hn := h.nodupUuids
      rw [hsplit] at hn
      simp only [List.map_append, List.map_cons, List.map_nil, List.append_assoc] at hn ⊢
      exact List.nodup_append.mpr
        ⟨(List.nodup_append.mp hn).1,
         (List.nodup_cons.mp (List.nodup_append.mp hn).2.1).2,
         fun x hx y hy heq =>
           (List.nodup_append.mp hn).2.2 x hx y (List.mem_cons_of_mem uuid hy) heq⟩
    · intro u l' hm
      rw [hflt, List.mem_append] at hm
      refine h.leasesWf u l' ?_
      rw [hsplit]
      rcases hm with hm | hm
      · exact List.mem_append_left _ (List.mem_append_left _ hm)
      · exact List.mem_append_right _ hm

theorem regState_step_arenaInv {policy : RegistrationPolicy} {s s' : RegState} {e : RegEv}
    (h : ArenaInv s.arena) (hs : RegState.step policy s e = some s') :
    ArenaInv s'.arena ∧ s'.arena.numSlots = s.arena.numSlots := by
  cases e with
  | beginArm _ _ _ =>
    dsimp only [RegState.step] at hs
    repeat' (split at hs; · cases hs)
    injection hs with hs'; subst hs'; exact ⟨h, rfl⟩
  | acquireArmLease callId =>
    dsimp only [RegState.step] at hs
    cases hfind : s.findArm callId with
    | none => simp only [hfind] at hs; cases hs
    | some arm =>
      simp only [hfind] at hs
      split at hs; · cases hs
      cases hacq : s.arena.acquireLease arm.uuid arm.blocks with
      | none =>
        simp only [hacq, Option.some.injEq] at hs; subst hs
        exact arena_releaseLease_inv s.arena arm.uuid h
      | some a' =>
        simp only [hacq, Option.some.injEq] at hs; subst hs
        exact arena_acquireLease_inv h hacq
  | finishArm callId =>
    dsimp only [RegState.step] at hs
    cases hfind : s.findArm callId with
    | none => simp only [hfind] at hs; cases hs
    | some arm =>
      simp only [hfind] at hs
      split at hs; · cases hs
      split at hs
      · injection hs with hs'; subst hs'
        exact arena_releaseLease_inv s.arena arm.uuid h
      · injection hs with hs'; subst hs'; exact ⟨h, rfl⟩
  | settleSession uuid =>
    dsimp only [RegState.step] at hs
    split at hs; · cases hs
    injection hs with hs'; subst hs'
    exact arena_releaseLease_inv s.arena uuid h

theorem regState_reachable_arenaInv {policy : RegistrationPolicy} {numSlots : Nat}
    {s : RegState} (hr : (RegState.sys policy numSlots).Reachable s) :
    ArenaInv s.arena ∧ s.arena.numSlots = numSlots :=
  (RegState.sys policy numSlots).reachable_induction
    (P := fun st => ArenaInv st.arena ∧ st.arena.numSlots = numSlots)
    ⟨PoolStaging.init_inv numSlots, rfl⟩
    (fun _ _ _ hi hs =>
      let ⟨hinv', hns'⟩ := regState_step_arenaInv hi.1 hs
      ⟨hinv', hns'.trans hi.2⟩)
    hr

end TpuSyncVerify.Transfer.Reshard.StagingMultiRequest

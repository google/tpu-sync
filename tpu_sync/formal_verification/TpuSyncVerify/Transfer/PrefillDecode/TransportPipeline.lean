import TpuSyncVerify.Transfer.PrefillDecode.Transport
import TpuSyncVerify.Transfer.PrefillDecode.Pipeline

/-!
# Transport-to-pipeline stuttering refinement

Composes receiver-side stream accounting (`PrefillDecode/Transport.lean`:
`BlockTransportServerPushSession::layer_progress_` under both the chunk-count
and sender-declared completion contracts) with the layer-indexed prefill-to-decode
data pipeline (`PrefillDecode/Pipeline.lean`).

Every non-final chunk **stutters** on the underlying `Pipeline` state
(`s'.pipe = s.pipe`, zero abstract steps); the completing chunk of layer `l`
fires `Pipeline.land l` (one abstract step), and a rejected over-delivery from
a dishonest sender fires `Pipeline.recv .cancel` (one abstract step). Raw
`Pipeline.land` is disabled so every layer landing must pass through
`CompleteIncomingPush`. All other `Pipeline.Ev` steps (including
`Recv.netAccount`) are forwarded unmodified; the stronger bound
`issued * cfg.perLayer ≤ blocks` (and hence
`layersAccounted * cfg.perLayer ≤ blocks`) is proved non-circularly under
`cfg.WF` and `cfg.honest = true`.

File aliases:
`bts.cc` = `tpu_sync/transport/block_transport_session.cc`,
`base.cc` = `tpu_sync/kv_cache/kv_cache_manager_base.cc`.

## State

| Field | Role |
|---|---|
| `cfg` | `Transport.Cfg` (layer, sender, stream, block counts; `declared`; `honest`) |
| `pipe` | `Pipeline` (send/recv sessions, memories, handshake flags, per-layer ghost checklists) |
| `layers` | `List Transport.Layer` (`layer_progress_[l]` entries, ghost `sent`, ghost `dispatched`) |
| `blocks` | block units reported via `RecordBlockShards` (`blocks_received_per_shard_` collapsed to one shard) |

`Transport.Layer.pending` is kept at `0` in this composition; per-layer H2D
copy state lives in `pipe.h2dPendingL` / `pipe.h2dIssuedL` / `pipe.h2dReadyL`.

## Events

| Event | Effect on `pipe` |
|---|---|
| `streamChunk l sender` (non-final chunk, `fire = false`, `reject = false`) | stutters (`0` steps): updates `layers` and `blocks` |
| `streamChunk l sender` (completing chunk, `fire = true`, `reject = false`) | `1` step: `Pipeline.step (.land l)`, updates `layers` (with retirement) and `blocks` |
| `streamChunk l sender` (rejected chunk, `reject = true`) | `1` step: `Pipeline.step (.recv .cancel)`, records `entry` and `sent` |
| `pipe (.land _)` | disabled (`none`); landing must come from `streamChunk` |
| `pipe e` (all other `Pipeline.Ev`) | `1` step: `Pipeline.step e` |

## Lock scopes

`BeginIncomingPush` and `EndIncomingPush` are modeled by
`.pipe (.recv .pushBegin)` and `.pipe (.recv .pushEnd)`. Each `streamChunk`
models `CompleteIncomingPush` and `OnBlockShardsReceived` (and
`EndIncomingPush`'s `Finish(InternalError)` on `reject = true`) on a single
push-session `mu_` critical section inside an open push lease
(`pipe.recv.pushes ≠ 0`). Because `pushes` is a session counter, one open
lease allows multiple `streamChunk` steps — a sound over-approximation of
per-stream `StartStream` leases that still forbids any chunk after staging
release (`hasStaging = false → pushes = 0`). Session-side and callback lock
scopes are inherited verbatim from `Pipeline.lean` and `Transport.lean`.

## Assumptions

Inherits `Pipeline` A1–A4 (`Pipeline.lean`) and `Transport` A1–A5
(`Transport.lean`). In particular, `Safe` requires `cfg.WF` (including
`chunkSingle` for chunk-count transfers) and `cfg.honest = true` (`Transport`
A4). `streamChunk` delegates completing chunks (`fire = true`) to
`Pipeline.land l`, whose `landedL[l]? = some false` guard blocks a dishonest
post-retirement second completion instead of double-dispatching (see
`Transport.trace_dup_after_retirement`); on honest configs, `fire = true`
always finds `landedL[l]? = some false`.

Two abstraction boundaries are kept explicit:
* **Partial staging writes on non-final chunks.** In C++, chunks `1..k-1`
  write partial data into `decodeStaging[l]` via `ReadVExact` before chunk `k`
  calls `OnLayerReceived(l)`. Here chunks `1..k-1` stutter on
  `pipe.decodeStaging[l]` and chunk `k` writes `.kv l` atomically via
  `Pipeline.land l`, which is observationally equivalent because `Pipeline`
  cannot read `decodeStaging[l]` (`h2dReady l`) until `landedL[l] = true`,
  while `pushes ≠ 0` pins staging across all chunks.
* **Multi-sender data source (`declared = true, numSenders > 1`).** `pipe.send`
  and `pipe.wire[l]` abstract the combined multi-sender payload of layer `l`,
  while `layers` tracks each sender's stream count individually.

The stuttering-refinement, `attention_safe`, `attention_safe_unregistered`,
`NoOpLeak`, and progress theorems hold unconditionally for every
`cfg : Transport.Cfg` under this transition relation.

## Properties

* Stuttering refinement: `step_pipe_stutter`, `runFrom_pipe`,
  `reachable_pipe`, `reachable_unregistered_pipe`, `attention_safe`,
  `attention_safe_unregistered`.
* Under `cfg.WF` and `cfg.honest = true` (`reachable_safe`,
  `reachable_unregistered_safe`):
  - `Pipeline.Safe s.pipe` (lifted directly via `reachable_pipe`).
  - `OnceDispatched`: each layer dispatches at most once, and
    `landedL[l]? = some (decide (L.dispatched = 1))`.
  - `NetworkSound`: `issued * cfg.perLayer ≤ blocks`,
    `layersAccounted * cfg.perLayer ≤ blocks`, and `cfg.target ≤ blocks`
    implies every layer dispatched and landed.
  - `PublishedAllChunksLanded`: `recv.published = some true` implies
    `decodeHbm = Pipeline.good cfg.numLayers`, every layer received all
    `numSenders * numStreams` chunks and dispatched once, and
    `blocks = cfg.target`.
* Progress & liveness: `reachable_can_settle`,
  `reachable_unregistered_can_settle`, `reachable_can_handoff`,
  `reachable_noOpLeak`.

## Source map

Generated by `tools/resolve_anchors.py`.

<!-- source-map:begin -->
| File | Symbol / anchor | Lines |
|---|---|---|
| `bts.cc` | `BeginIncomingPush` | `:242-256` |
| `bts.cc` | `EndIncomingPush` | `:258-271` |
| `bts.cc` | `BlockTransportServerPushSession::StartStream` | `:371-505` |
| `bts.cc` | `BlockTransportServerPushSession::CompleteIncomingPush` | `:724-893` |
| `base.cc` | `KVCacheManagerBase::OnBlockShardsReceived` | `:3323-3341` |
| `base.cc` | `KVCacheManagerBase::OnLayerReceived` | `:3345-3354` |
<!-- source-map:end -->
-/

namespace TpuSyncVerify.Transfer.PrefillDecode

/-- Composed state pairing `Pipeline` with `BlockTransportServerPushSession`
multi-chunk / multi-sender arrival accounting. -/
structure TransportPipeline where
  cfg : Transport.Cfg
  pipe : Pipeline
  layers : List Transport.Layer
  blocks : Nat
  deriving Repr, DecidableEq

namespace TransportPipeline

/-- Initial state for a registered transfer with `c.numLayers` layers. -/
def init (c : Transport.Cfg) : TransportPipeline :=
  { cfg := c,
    pipe := Pipeline.init c.numLayers,
    layers := List.replicate c.numLayers (Transport.freshLayer c),
    blocks := 0 }

/-- Initial state before `NotifyForRead` registers the producer offer. -/
def initUnregistered (c : Transport.Cfg) : TransportPipeline :=
  { init c with pipe := Pipeline.initUnregistered c.numLayers }

inductive Ev where
  | streamChunk (layer sender : Nat)
  | pipe (e : Pipeline.Ev)
  deriving Repr, DecidableEq

/-- One incoming stream chunk for `(layer, sender)` inside an open push lease
(`pipe.recv.pushes ≠ 0`). Non-final chunks stutter on `pipe`; the completing
chunk fires `Pipeline.land layer`; a rejected chunk fires
`Pipeline.recv .cancel`. -/
def streamChunk (s : TransportPipeline) (l sender : Nat) : Option TransportPipeline :=
  if s.pipe.recv.pushes ≠ 0 then
    match s.pipe.wire[l]?, s.layers[l]? with
    | some cell, some L =>
      if cell = .blank then none
      else if s.cfg.numSenders ≤ sender then none
      else if s.cfg.honest && s.cfg.numStreams ≤ L.sent.getD sender 0 then none
      else
        match Transport.completePush s.cfg (L.entry.getD (Transport.freshProgress s.cfg)) sender with
        | (p', fire, reject) =>
          let sent' := L.sent.set sender (L.sent.getD sender 0 + 1)
          if reject then
            (Pipeline.step s.pipe (.recv .cancel)).map fun pipe' =>
              { s with pipe := pipe',
                       layers := s.layers.set l { L with entry := some p', sent := sent' } }
          else
            let L' : Transport.Layer :=
              { entry := some p', sent := sent',
                dispatched := if fire then L.dispatched + 1 else L.dispatched,
                pending := 0 }
            let layers' := Transport.retire (s.layers.set l L')
            let blocks' := s.blocks + s.cfg.blocksPerStream
            if fire then
              (Pipeline.step s.pipe (.land l)).map fun pipe' =>
                { s with pipe := pipe', layers := layers', blocks := blocks' }
            else
              some { s with layers := layers', blocks := blocks' }
    | _, _ => none
  else none

/-- Pipeline step wrapper: raw `.land _` is disabled so landing must pass
through `streamChunk`; every other `Pipeline.Ev` (including `.recv .netAccount`)
is forwarded unmodified. -/
def pipeStep (s : TransportPipeline) (e : Pipeline.Ev) : Option TransportPipeline :=
  match e with
  | .land _ => none
  | _ => (Pipeline.step s.pipe e).map fun pipe' => { s with pipe := pipe' }

def step (s : TransportPipeline) : Ev → Option TransportPipeline
  | .streamChunk l sender => s.streamChunk l sender
  | .pipe e => s.pipeStep e

def sys (c : Transport.Cfg) : System TransportPipeline Ev := ⟨init c, step⟩

def sysUnregistered (c : Transport.Cfg) : System TransportPipeline Ev :=
  ⟨initUnregistered c, step⟩

/-! ## Stuttering refinement (unconditional) -/

private theorem streamChunk_some {s s' : TransportPipeline} {l sender : Nat}
    (hs : streamChunk s l sender = some s') :
    ∃ cell L p' fire reject,
      s.pipe.recv.pushes ≠ 0 ∧
      s.pipe.wire[l]? = some cell ∧
      s.layers[l]? = some L ∧
      cell ≠ .blank ∧
      sender < s.cfg.numSenders ∧
      (s.cfg.honest && decide (s.cfg.numStreams ≤ L.sent.getD sender 0)) = false ∧
      Transport.completePush s.cfg (L.entry.getD (Transport.freshProgress s.cfg)) sender =
        (p', fire, reject) ∧
      (let sent' := L.sent.set sender (L.sent.getD sender 0 + 1)
       (reject = true ∧
         ∃ pipe', Pipeline.step s.pipe (.recv .cancel) = some pipe' ∧
           s' = { s with pipe := pipe',
                         layers := s.layers.set l { L with entry := some p', sent := sent' } }) ∨
       (reject = false ∧
         let L' : Transport.Layer :=
           { entry := some p', sent := sent',
             dispatched := if fire then L.dispatched + 1 else L.dispatched,
             pending := 0 }
         let layers' := Transport.retire (s.layers.set l L')
         let blocks' := s.blocks + s.cfg.blocksPerStream
         (fire = true ∧
           ∃ pipe', Pipeline.step s.pipe (.land l) = some pipe' ∧
             s' = { s with pipe := pipe', layers := layers', blocks := blocks' }) ∨
         (fire = false ∧
           s' = { s with layers := layers', blocks := blocks' }))) := by
  unfold streamChunk at hs
  split at hs
  · rename_i hpush
    cases hwire : s.pipe.wire[l]? with
    | none => simp [hwire] at hs
    | some cell =>
      cases hL : s.layers[l]? with
      | none => simp [hwire, hL] at hs
      | some L =>
        simp only [hwire, hL] at hs
        split at hs
        · cases hs
        · rename_i hnb
          split at hs
          · cases hs
          · rename_i hsend
            split at hs
            · cases hs
            · rename_i hhon
              have hhonF :
                  (s.cfg.honest && decide (s.cfg.numStreams ≤ L.sent.getD sender 0)) = false := by
                cases hb : (s.cfg.honest && decide (s.cfg.numStreams ≤ L.sent.getD sender 0))
                · rfl
                · exact absurd hb hhon
              cases hcp : Transport.completePush s.cfg
                  (L.entry.getD (Transport.freshProgress s.cfg)) sender with
              | mk p' fr =>
                cases fr with
                | mk fire reject =>
                  simp only [hcp] at hs
                  refine ⟨cell, L, p', fire, reject, hpush, rfl, rfl, hnb, by omega, hhonF, hcp, ?_⟩
                  cases reject with
                  | true =>
                    simp only [↓reduceIte] at hs
                    rcases Option.map_eq_some_iff.mp hs with ⟨pipe', hpipe', rfl⟩
                    exact Or.inl ⟨rfl, pipe', hpipe', rfl⟩
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte] at hs
                    refine Or.inr ⟨rfl, ?_⟩
                    cases fire with
                    | true =>
                      simp only [↓reduceIte] at hs
                      rcases Option.map_eq_some_iff.mp hs with ⟨pipe', hpipe', rfl⟩
                      exact Or.inl ⟨rfl, pipe', hpipe', rfl⟩
                    | false =>
                      simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hs
                      exact Or.inr ⟨rfl, hs.symm⟩
  · cases hs

private theorem pipeStep_some {s s' : TransportPipeline} {pe : Pipeline.Ev}
    (hs : pipeStep s pe = some s') :
    s'.cfg = s.cfg ∧ s'.layers = s.layers ∧ s'.blocks = s.blocks ∧
      Pipeline.step s.pipe pe = some s'.pipe := by
  cases pe with
  | land _ => simp [pipeStep] at hs
  | _ =>
    simp only [pipeStep] at hs
    rcases Option.map_eq_some_iff.mp hs with ⟨p', hp', rfl⟩
    exact ⟨rfl, rfl, rfl, hp'⟩

theorem step_cfg {s s' : TransportPipeline} {e : Ev} (hs : step s e = some s') :
    s'.cfg = s.cfg := by
  cases e with
  | streamChunk l sender =>
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hbr⟩ := streamChunk_some hs
    rcases hbr with ⟨_, _, _, rfl⟩ | ⟨_, ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩⟩ <;> rfl
  | pipe pe => exact (pipeStep_some hs).1

/-- Every `TransportPipeline` step either stutters on `pipe` (zero abstract
steps) or matches one `Pipeline.step` transition. -/
theorem step_pipe_stutter {s s' : TransportPipeline} {e : Ev} (hs : step s e = some s') :
    s'.pipe = s.pipe ∨ ∃ pe, Pipeline.step s.pipe pe = some s'.pipe := by
  cases e with
  | streamChunk l sender =>
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hbr⟩ := streamChunk_some hs
    rcases hbr with ⟨_, pipe', hpipe', rfl⟩ | ⟨_, ⟨_, pipe', hpipe', rfl⟩ | ⟨_, rfl⟩⟩
    · exact Or.inr ⟨.recv .cancel, hpipe'⟩
    · exact Or.inr ⟨.land l, hpipe'⟩
    · exact Or.inl rfl
  | pipe pe => exact Or.inr ⟨pe, (pipeStep_some hs).2.2.2⟩

private theorem runFrom_pipe_aux {n : Nat} :
    ∀ (evs : List Ev) {s s' : TransportPipeline},
      System.runFrom ⟨s, step⟩ s evs = some s' →
      ∃ pevs, (Pipeline.sys n).runFrom s.pipe pevs = some s'.pipe
  | [], _, _, hr => by
    simp only [System.runFrom, List.foldlM_nil] at hr
    cases hr
    exact ⟨[], rfl⟩
  | e :: evs, s, s', hr => by
    simp only [System.runFrom, List.foldlM_cons] at hr
    cases hs : step s e with
    | none => simp [hs] at hr
    | some s₁ =>
      have hr' : System.runFrom ⟨s₁, step⟩ s₁ evs = some s' := by
        simpa [System.runFrom, hs] using hr
      obtain ⟨pevs, hpevs⟩ := @runFrom_pipe_aux n evs s₁ s' hr'
      rcases step_pipe_stutter hs with heq | ⟨pe, hpe⟩
      · exact ⟨pevs, heq ▸ hpevs⟩
      · exact ⟨pe :: pevs, by
          simp only [System.runFrom, Pipeline.sys, List.foldlM_cons, hpe]
          simpa [System.runFrom, Pipeline.sys] using hpevs⟩

theorem runFrom_pipe {c : Transport.Cfg} {s s' : TransportPipeline} {evs : List Ev}
    (hr : (sys c).runFrom s evs = some s') :
    ∃ pevs, (Pipeline.sys c.numLayers).runFrom s.pipe pevs = some s'.pipe :=
  runFrom_pipe_aux evs hr

theorem runFrom_pipe_unregistered {c : Transport.Cfg} {s s' : TransportPipeline} {evs : List Ev}
    (hr : (sysUnregistered c).runFrom s evs = some s') :
    ∃ pevs, (Pipeline.sysUnregistered c.numLayers).runFrom s.pipe pevs = some s'.pipe := by
  obtain ⟨pevs, hpevs⟩ := @runFrom_pipe_aux c.numLayers evs s s' hr
  exact ⟨pevs, hpevs⟩

theorem reachable_pipe {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sys c).Reachable s) : (Pipeline.sys c.numLayers).Reachable s.pipe := by
  induction hr with
  | init => exact System.Reachable.init
  | step _ hs ih =>
    rcases step_pipe_stutter hs with heq | ⟨pe, hpe⟩
    · exact heq ▸ ih
    · exact System.Reachable.step ih hpe

theorem reachable_unregistered_pipe {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sysUnregistered c).Reachable s) :
    (Pipeline.sysUnregistered c.numLayers).Reachable s.pipe := by
  induction hr with
  | init => exact System.Reachable.init
  | step _ hs ih =>
    rcases step_pipe_stutter hs with heq | ⟨pe, hpe⟩
    · exact heq ▸ ih
    · exact System.Reachable.step ih hpe

/-- Once `done_recving` is published, decode HBM holds `Pipeline.good c.numLayers`
for the rest of the run — lifted directly from `Pipeline.attention_safe`. -/
theorem attention_safe {c : Transport.Cfg} {s s' : TransportPipeline}
    (hr : (sys c).Reachable s) (hp : s.pipe.recv.published = some true)
    (evs : List Ev) (hrun : (sys c).runFrom s evs = some s') :
    s'.pipe.decodeHbm = Pipeline.good c.numLayers := by
  obtain ⟨pevs, hpevs⟩ := runFrom_pipe hrun
  exact Pipeline.attention_safe (reachable_pipe hr) hp pevs hpevs

private theorem unreg_numLayers_eq {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sysUnregistered c).Reachable s) : s.pipe.numLayers = c.numLayers := by
  induction hr with
  | init => rfl
  | step _ hs ih =>
    rcases step_pipe_stutter hs with heq | ⟨_, hpe⟩
    · rw [heq]; exact ih
    · exact (Pipeline.step_numLayers hpe).trans ih

/-- Unregistered counterpart of `attention_safe`: once `done_recving` is
published from an initially unregistered run, decode HBM holds
`Pipeline.good c.numLayers` for the rest of the run. -/
theorem attention_safe_unregistered {c : Transport.Cfg} {s s' : TransportPipeline}
    (hr : (sysUnregistered c).Reachable s) (hp : s.pipe.recv.published = some true)
    (evs : List Ev) (hrun : (sysUnregistered c).runFrom s evs = some s') :
    s'.pipe.decodeHbm = Pipeline.good c.numLayers := by
  have hinv := Pipeline.reachable_unregistered_inv (reachable_unregistered_pipe hr)
  obtain ⟨pevs, hpevs⟩ := runFrom_pipe_unregistered hrun
  have hquiet := @Pipeline.runFrom_decodeHbm_quiet c.numLayers pevs s.pipe s'.pipe
    hinv (by simp [hp]) hpevs
  rw [hquiet, ← unreg_numLayers_eq hr]
  exact (Pipeline.inv_safe hinv).1 hp

/-! ## Properties -/

/-- `layers` covers all `c.numLayers` layers, each layer is dispatched at most
once, and `Pipeline.landedL` agrees with the transport dispatch flag on every
layer. -/
def OnceDispatched (c : Transport.Cfg) (s : TransportPipeline) : Prop :=
  s.layers.length = c.numLayers ∧
  (∀ L ∈ s.layers, L.dispatched ≤ 1) ∧
  (∀ (l : Nat) (L : Transport.Layer), s.layers[l]? = some L →
    s.pipe.landedL[l]? = some (decide (L.dispatched = 1)))

/-- Every issued H2D layer (and hence every accounted layer) is backed by a full
layer of transport block units, and reaching `c.target` implies every layer was
dispatched and landed. -/
def NetworkSound (c : Transport.Cfg) (s : TransportPipeline) : Prop :=
  s.pipe.recv.issued * c.perLayer ≤ s.blocks ∧
  s.pipe.recv.layersAccounted * c.perLayer ≤ s.blocks ∧
  (c.target ≤ s.blocks →
    (∀ L ∈ s.layers, L.dispatched = 1) ∧
    (∀ l < c.numLayers, s.pipe.landedL[l]? = some true))

/-- Publishing `done_recving` guarantees correct decode HBM, full chunk
delivery and single dispatch on every layer, and exact block accounting. -/
def PublishedAllChunksLanded (c : Transport.Cfg) (s : TransportPipeline) : Prop :=
  s.pipe.recv.published = some true →
    s.pipe.decodeHbm = Pipeline.good c.numLayers ∧
    (∀ L ∈ s.layers, Transport.fullB c L.sent = true ∧ L.dispatched = 1) ∧
    s.blocks = c.target

def Safe (c : Transport.Cfg) (s : TransportPipeline) : Prop :=
  Pipeline.Safe s.pipe ∧ OnceDispatched c s ∧ NetworkSound c s ∧ PublishedAllChunksLanded c s

/-! ## Inductive invariant (honest senders) -/

structure Inv (c : Transport.Cfg) (s : TransportPipeline) : Prop where
  cfgEq : s.cfg = c
  pipe : Pipeline.Inv s.pipe
  pipeLayers : s.pipe.numLayers = c.numLayers
  lenLanded : s.pipe.landedL.length = c.numLayers
  lenLayers : s.layers.length = c.numLayers
  layers : ∀ L ∈ s.layers, Transport.LInv c L
  blocks : s.blocks =
    c.blocksPerStream * Transport.natSum (s.layers.map fun (L : Transport.Layer) => Transport.natSum L.sent)
  landedFull : ∀ (l : Nat) (L : Transport.Layer), s.layers[l]? = some L →
    s.pipe.landedL[l]? = some (Transport.fullB c L.sent)

private theorem pipe_step_landedL_of_ne_land {p p' : Pipeline} {e : Pipeline.Ev}
    (hne : ∀ l, e ≠ .land l) (hs : Pipeline.step p e = some p') :
    p'.landedL = p.landedL := by
  cases e with
  | land l => exact absurd rfl (hne l)
  | _ =>
    (try (rename_i e; cases e)) <;> (try (rename_i ok; cases ok)) <;> pipe_cases hs <;>
    first | (obtain ⟨_, _, rfl⟩ := hs; rfl) | (cases hs <;> rfl) | cases hs

private theorem retire_getElem?_sent {ls : List Transport.Layer} {j : Nat} {M : Transport.Layer}
    (h : (Transport.retire ls)[j]? = some M) :
    ∃ M₀, ls[j]? = some M₀ ∧ M.sent = M₀.sent ∧ M.dispatched = M₀.dispatched := by
  unfold Transport.retire at h
  split at h
  · rw [List.getElem?_map] at h
    cases hm : ls[j]? with
    | none => simp [hm] at h
    | some M₀ =>
      simp [hm] at h
      subst h
      exact ⟨M₀, rfl, rfl, rfl⟩
  · exact ⟨M, h, rfl, rfl⟩

private theorem inv_init_aux (c : Transport.Cfg) (hwf : c.WF) (p : Pipeline)
    (hp : Pipeline.Inv p) (hpn : p.numLayers = c.numLayers)
    (hpl : p.landedL = List.replicate c.numLayers false) :
    Inv c { cfg := c, pipe := p,
            layers := List.replicate c.numLayers (Transport.freshLayer c),
            blocks := 0 } := by
  have hfresh : Transport.natSum (Transport.freshLayer c).sent = 0 := by
    simp [Transport.freshLayer, Transport.natSum_replicate_zero]
  have hfb : Transport.fullB c (Transport.freshLayer c).sent = false :=
    Transport.fullB_fresh_false hwf
  refine ⟨rfl, hp, hpn, by simp [hpl], by simp, ?_, ?_, ?_⟩
  · intro L hL
    rw [List.eq_of_mem_replicate hL]
    refine ⟨by simp [Transport.freshLayer], ?_, by simp [Transport.freshLayer], ?_, ?_,
      by simp [Transport.freshLayer]⟩
    · intro n hn; simp [Transport.freshLayer] at hn; omega
    · intro _; left; exact hfresh
    · change 0 = if Transport.fullB c (Transport.freshLayer c).sent then 1 else 0
      rw [hfb]; rfl
  · simp [hfresh, Transport.natSum_replicate_zero]
  · intro l L hL
    have hlt : l < c.numLayers := by
      have := TpuSyncVerify.lt_length_of_getElem?_eq hL
      simpa using this
    have hLeq : L = Transport.freshLayer c :=
      List.eq_of_mem_replicate (TpuSyncVerify.getElem?_mem hL)
    rw [hLeq, hpl, List.getElem?_replicate]
    simp [hlt, hfb]

theorem inv_init (c : Transport.Cfg) (hwf : c.WF) : Inv c (init c) :=
  inv_init_aux c hwf (Pipeline.init c.numLayers) (Pipeline.inv_init c.numLayers) rfl rfl

theorem inv_initUnregistered (c : Transport.Cfg) (hwf : c.WF) : Inv c (initUnregistered c) :=
  inv_init_aux c hwf (Pipeline.initUnregistered c.numLayers)
    (Pipeline.inv_initUnregistered c.numLayers) rfl rfl

private theorem all_full_of_blocks {c : Transport.Cfg} (hwf : c.WF) {s : TransportPipeline}
    (h : Inv c s) (hb : c.target ≤ s.blocks) :
    ∀ L ∈ s.layers, Transport.fullB c L.sent = true := by
  intro L hL
  rw [h.blocks] at hb
  have hle : ∀ n ∈ s.layers.map (fun L => Transport.natSum L.sent),
      n ≤ c.numSenders * c.numStreams := by
    intro n hn
    obtain ⟨M, hM, rfl⟩ := List.mem_map.mp hn
    exact (h.layers M hM).natSum_sent_le
  have hsum : (s.layers.map fun L => Transport.natSum L.sent).length *
      (c.numSenders * c.numStreams) ≤
      Transport.natSum (s.layers.map fun L => Transport.natSum L.sent) := by
    have hlen : (s.layers.map fun L => Transport.natSum L.sent).length = c.numLayers := by
      simp [h.lenLayers]
    rw [hlen]
    unfold Transport.Cfg.target Transport.Cfg.perLayer at hb
    have hb' : c.numLayers * (c.numSenders * c.numStreams) * c.blocksPerStream ≤
        Transport.natSum (s.layers.map fun L => Transport.natSum L.sent) * c.blocksPerStream := by
      calc c.numLayers * (c.numSenders * c.numStreams) * c.blocksPerStream
          = c.numSenders * c.numStreams * c.blocksPerStream * c.numLayers := by
            rw [Nat.mul_comm c.numLayers, Nat.mul_right_comm]
        _ ≤ c.blocksPerStream *
            Transport.natSum (s.layers.map fun L => Transport.natSum L.sent) := hb
        _ = _ := Nat.mul_comm _ _
    exact Nat.le_of_mul_le_mul_right hb' hwf.blocks
  have hfullL := Transport.all_eq_of_natSum_ge hle hsum _ (List.mem_map.mpr ⟨L, hL, rfl⟩)
  have hLinv := h.layers L hL
  rw [Transport.fullB_iff]
  exact Transport.all_eq_of_natSum_ge hLinv.sentLe (by rw [hLinv.sentLen]; omega)

private theorem natSum_eq_length_mul {k : Nat} :
    ∀ {l : List Nat}, (∀ n ∈ l, n = k) → Transport.natSum l = l.length * k
  | [], _ => by simp [Transport.natSum]
  | n :: ns, h => by
    have hn : n = k := h n (List.mem_cons_self ..)
    have hns := natSum_eq_length_mul (fun m hm => h m (List.mem_cons_of_mem _ hm))
    simp [Transport.natSum, hn, hns, Nat.succ_mul, Nat.add_comm]

private theorem natSum_full_layer {c : Transport.Cfg} {L : Transport.Layer}
    (hL : Transport.LInv c L) (hf : Transport.fullB c L.sent = true) :
    Transport.natSum L.sent = c.numSenders * c.numStreams := by
  rw [natSum_eq_length_mul ((Transport.fullB_iff c L.sent).mp hf), hL.sentLen]

private theorem countTrue_mul_le_natSum :
    ∀ {bs : List Bool} {ns : List Nat} {k : Nat},
      bs.length = ns.length →
      (∀ (i : Nat), bs[i]? = some true → ns[i]? = some k) →
      countTrue bs * k ≤ Transport.natSum ns
  | [], [], _, _, _ => by simp [countTrue, Transport.natSum]
  | b :: bs, n :: ns, k, hlen, hmatch => by
    simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
    have ih := countTrue_mul_le_natSum (bs := bs) (ns := ns) (k := k) hlen
      (fun i hi => hmatch (i + 1) (by simpa using hi))
    simp only [countTrue, Transport.natSum, Nat.add_mul]
    cases b with
    | false => simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]; omega
    | true =>
      have hn : n = k := by simpa using hmatch 0 rfl
      simp only [↓reduceIte, Nat.one_mul, hn]; omega

private theorem inv_issued_blocks {c : Transport.Cfg} {s : TransportPipeline} (h : Inv c s) :
    s.pipe.recv.issued * c.perLayer ≤ s.blocks := by
  have hlen : s.pipe.h2dIssuedL.length =
      (s.layers.map fun (L : Transport.Layer) => Transport.natSum L.sent).length := by
    rw [h.pipe.chk_h2dIssued.len, h.pipeLayers, List.length_map, h.lenLayers]
  have hmatch : ∀ (i : Nat), s.pipe.h2dIssuedL[i]? = some true →
      (s.layers.map fun (L : Transport.Layer) => Transport.natSum L.sent)[i]? =
        some (c.numSenders * c.numStreams) := by
    intro i hi
    have hlt : i < s.layers.length := by
      have := TpuSyncVerify.lt_length_of_getElem?_eq hi
      rw [h.pipe.chk_h2dIssued.len, h.pipeLayers, ← h.lenLayers] at this
      exact this
    have hL : s.layers[i]? = some s.layers[i] := List.getElem?_eq_getElem hlt
    have hland := h.pipe.issued_landed i hi
    rw [h.landedFull i s.layers[i] hL] at hland
    have hfull : Transport.fullB c s.layers[i].sent = true := Option.some.inj hland
    have hsum := natSum_full_layer (h.layers s.layers[i] (TpuSyncVerify.getElem?_mem hL)) hfull
    rw [List.getElem?_map, hL, Option.map_some, hsum]
  have hle := countTrue_mul_le_natSum hlen hmatch
  rw [h.pipe.chk_h2dIssued.cnt_eq] at hle
  rw [h.blocks]
  unfold Transport.Cfg.perLayer
  calc s.pipe.recv.issued * (c.numSenders * c.numStreams * c.blocksPerStream)
      = s.pipe.recv.issued * (c.numSenders * c.numStreams) * c.blocksPerStream :=
        (Nat.mul_assoc _ _ _).symm
    _ = c.blocksPerStream * (s.pipe.recv.issued * (c.numSenders * c.numStreams)) :=
        Nat.mul_comm _ _
    _ ≤ c.blocksPerStream *
        Transport.natSum (s.layers.map fun (L : Transport.Layer) => Transport.natSum L.sent) :=
        Nat.mul_le_mul_left _ hle

private theorem natSum_full_blocks {c : Transport.Cfg} {s : TransportPipeline} (h : Inv c s)
    (hall : ∀ L ∈ s.layers, Transport.fullB c L.sent = true) :
    s.blocks = c.target := by
  rw [h.blocks]
  have hsum :
      Transport.natSum (s.layers.map fun (L : Transport.Layer) => Transport.natSum L.sent) =
      (s.layers.map fun (L : Transport.Layer) => Transport.natSum L.sent).length *
        (c.numSenders * c.numStreams) :=
    natSum_eq_length_mul fun n hn => by
      obtain ⟨L, hL, rfl⟩ := List.mem_map.mp hn
      exact natSum_full_layer (h.layers L hL) (hall L hL)
  rw [hsum, List.length_map, h.lenLayers]
  unfold Transport.Cfg.target Transport.Cfg.perLayer
  rw [Nat.mul_comm c.blocksPerStream, Nat.mul_right_comm c.numLayers,
    Nat.mul_comm c.numLayers, Nat.mul_comm (c.numSenders * c.numStreams) c.blocksPerStream]
  exact (Nat.mul_right_comm _ _ _).symm

theorem step_inv {c : Transport.Cfg} (hwf : c.WF) (hh : c.honest = true)
    {s s' : TransportPipeline} {e : Ev} (h : Inv c s) (hs : step s e = some s') :
    Inv c s' := by
  cases e with
  | streamChunk l sender =>
    obtain ⟨cell, L, p'', fire, reject, hpush, hcell, hL, hnb, hsender, hguard, hcp', hbr⟩ :=
      streamChunk_some hs
    have hcfg : s.cfg = c := h.cfgEq
    rw [hcfg] at hsender hguard hcp' hbr
    have hLinv := h.layers L (TpuSyncVerify.getElem?_mem hL)
    have hsi : sender < L.sent.length := by rw [hLinv.sentLen]; omega
    obtain ⟨a, haEq⟩ := Transport.getElem?_of_lt_length hsi
    have hgetD : L.sent.getD sender 0 = a := Transport.getD_eq_of_getElem? haEq
    have ha : a < c.numStreams := by
      simp only [hh, Bool.true_and, hgetD, decide_eq_false_iff_not, Nat.not_le] at hguard
      exact hguard
    obtain ⟨p', hcp, hE'⟩ :=
      Transport.completePush_honest hwf (hLinv.entryInv_getD hwf haEq ha) hLinv.sentLen haEq ha
    rw [hcp] at hcp'
    cases hcp'
    have hsentSum : Transport.natSum (L.sent.set sender (a + 1)) = Transport.natSum L.sent + 1 := by
      have := Transport.natSum_set (x := a + 1) haEq; omega
    have hdisp0 : L.dispatched = 0 := by
      rw [hLinv.disp, Transport.fullB_false_of_lt haEq ha]; rfl
    let L' : Transport.Layer :=
      { entry := some p'', sent := L.sent.set sender (a + 1),
        dispatched := if Transport.fullB c (L.sent.set sender (a + 1)) then L.dispatched + 1
                      else L.dispatched,
        pending := 0 }
    have hLnew : Transport.LInv c L' := by
      refine ⟨by simp [L', hLinv.sentLen], ?_, ?_, by simp [L'], ?_, Nat.zero_le _⟩
      · intro n hn
        rcases mem_set_cases hn with rfl | hn
        · omega
        · exact hLinv.sentLe n hn
      · intro q hq
        have hpq : p'' = q := by simpa [L'] using hq
        subst hpq; exact hE'
      · simp [L', hdisp0]
    have hsetKeys := Transport.natSum_map_set (fun M : Transport.Layer => Transport.natSum M.sent)
      (i := l) hL (x := L')
    have hL'sent : Transport.natSum L'.sent = Transport.natSum L.sent + 1 := hsentSum
    rw [hL'sent] at hsetKeys
    have hblocks' : s.blocks + c.blocksPerStream =
        c.blocksPerStream *
          Transport.natSum ((Transport.retire (s.layers.set l L')).map
            fun M => Transport.natSum M.sent) := by
      rw [Transport.retire_map_sent, h.blocks, Nat.mul_comm c.blocksPerStream,
        Nat.mul_comm c.blocksPerStream, ← Nat.succ_mul]
      congr 1; omega
    have hlayers' : ∀ M ∈ Transport.retire (s.layers.set l L'), Transport.LInv c M := by
      intro M hM
      rcases Transport.mem_retire hM with hM | ⟨M₀, hM₀, hc, rfl⟩
      · rcases mem_set_cases hM with rfl | hM
        · exact hLnew
        · exact h.layers M hM
      · rcases mem_set_cases hM₀ with rfl | hM₀
        · exact hLnew.clear hc
        · exact (h.layers M₀ hM₀).clear hc
    have hlenL : l < s.layers.length := TpuSyncVerify.lt_length_of_getElem?_eq hL
    have hlenLand : l < s.pipe.landedL.length := by rw [h.lenLanded, ← h.lenLayers]; exact hlenL
    rcases hbr with ⟨hrej, _⟩ | ⟨_, hfire⟩
    · cases hrej
    · dsimp only at hfire
      rw [hgetD] at hfire
      rcases hfire with ⟨hft, pipe', hpipe', rfl⟩ | ⟨hff, rfl⟩
      · have hlandFalse : s.pipe.landedL[l]? = some false := by
          have := h.landedFull l L hL
          rwa [Transport.fullB_false_of_lt haEq ha] at this
        have hpipeSpec : pipe' = { s.pipe with
            decodeStaging := s.pipe.decodeStaging.set l cell,
            landedL := s.pipe.landedL.set l true } := by
          simp [Pipeline.step, Pipeline.land, hpush, hlandFalse, hcell, hnb] at hpipe'
          exact hpipe'.symm
        have hpipeInv' := Pipeline.step_inv h.pipe hpipe'
        have hpn' : pipe'.numLayers = c.numLayers :=
          (Pipeline.step_numLayers hpipe').trans h.pipeLayers
        have hlenLand' : pipe'.landedL.length = c.numLayers := by
          simp [hpipeSpec, h.lenLanded]
        refine ⟨rfl, hpipeInv', hpn', hlenLand',
          by rw [Transport.retire_length, List.length_set, h.lenLayers],
          hlayers', hblocks', ?_⟩
        intro j M hM
        obtain ⟨M₀, hM₀, hMs, _⟩ := retire_getElem?_sent hM
        rw [hMs, hpipeSpec]
        by_cases hjl : j = l
        · subst hjl
          rw [List.getElem?_set_self hlenL] at hM₀
          cases hM₀
          dsimp only [L']
          simp only [hft, List.getElem?_set_self hlenLand]
        · rw [List.getElem?_set_ne (Ne.symm hjl)] at hM₀
          rw [List.getElem?_set_ne (Ne.symm hjl)]
          exact h.landedFull j M₀ hM₀
      · refine ⟨rfl, h.pipe, h.pipeLayers, h.lenLanded,
          by rw [Transport.retire_length, List.length_set, h.lenLayers],
          hlayers', hblocks', ?_⟩
        intro j M hM
        obtain ⟨M₀, hM₀, hMs, _⟩ := retire_getElem?_sent hM
        rw [hMs]
        by_cases hjl : j = l
        · subst hjl
          rw [List.getElem?_set_self hlenL] at hM₀
          cases hM₀
          dsimp only [L']
          simp only [hff]
          have := h.landedFull j L hL
          rwa [Transport.fullB_false_of_lt haEq ha] at this
        · rw [List.getElem?_set_ne (Ne.symm hjl)] at hM₀
          exact h.landedFull j M₀ hM₀
  | pipe pe =>
    cases pe with
    | land _ => simp [step, pipeStep] at hs
    | _ =>
      dsimp only [step] at hs
      obtain ⟨hcEq, hlsEq, hbEq, hpipe'⟩ := pipeStep_some hs
      have hlandEq := pipe_step_landedL_of_ne_land (by intro _; simp) hpipe'
      exact ⟨hcEq.trans h.cfgEq, Pipeline.step_inv h.pipe hpipe',
        (Pipeline.step_numLayers hpipe').trans h.pipeLayers,
        hlandEq.symm ▸ h.lenLanded, hlsEq.symm ▸ h.lenLayers,
        hlsEq.symm ▸ h.layers, hlsEq.symm ▸ hbEq.symm ▸ h.blocks,
        fun j M hM => hlandEq.symm ▸ h.landedFull j M (hlsEq ▸ hM)⟩

theorem inv_safe {c : Transport.Cfg} (hwf : c.WF) {s : TransportPipeline} (h : Inv c s) :
    Safe c s := by
  have hpSafe := Pipeline.inv_safe h.pipe
  have hissBlocks := inv_issued_blocks h
  have haccLe : s.pipe.recv.layersAccounted ≤ s.pipe.recv.issued :=
    (Recv.inv_safe h.pipe.recv).2.2.2.2.2.2.1.2.2.2.2
  refine ⟨hpSafe, ⟨h.lenLayers, fun L hL => (h.layers L hL).disp_le_one, ?_⟩,
    ⟨hissBlocks, Nat.le_trans (Nat.mul_le_mul_right _ haccLe) hissBlocks, ?_⟩, ?_⟩
  · intro l L hL
    have hdisp := (h.layers L (TpuSyncVerify.getElem?_mem hL)).disp
    have hfull := h.landedFull l L hL
    rw [hfull, hdisp]
    cases Transport.fullB c L.sent <;> rfl
  · intro hb
    have hall := all_full_of_blocks hwf h hb
    refine ⟨?_, ?_⟩
    · intro L hL
      rw [(h.layers L hL).disp, hall L hL]; rfl
    · intro l hl
      have hlt : l < s.layers.length := by rw [h.lenLayers]; exact hl
      have hL : s.layers[l]? = some s.layers[l] := List.getElem?_eq_getElem hlt
      rw [h.landedFull l s.layers[l] hL, hall s.layers[l] (TpuSyncVerify.getElem?_mem hL)]
  · intro hp
    have hgood : s.pipe.decodeHbm = Pipeline.good c.numLayers := h.pipeLayers ▸ hpSafe.1 hp
    have hready : s.pipe.recv.ready = s.pipe.numLayers :=
      Pipeline.inv_recv_ready_eq_of_published_ok h.pipe hp
    have hall : ∀ L ∈ s.layers, Transport.fullB c L.sent = true := by
      intro L hL
      obtain ⟨l, hLeq⟩ := List.mem_iff_getElem?.mp hL
      have hl' : l < s.pipe.numLayers := by
        have := TpuSyncVerify.lt_length_of_getElem?_eq hLeq
        rw [h.lenLayers, ← h.pipeLayers] at this
        exact this
      have hr := (h.pipe.chk_h2dReady.cast_cnt hready).all_true hl'
      have hlandTrue := h.pipe.issued_landed l (h.pipe.ready_issued l hr)
      rw [h.landedFull l L hLeq] at hlandTrue
      exact Option.some.inj hlandTrue
    exact ⟨hgood,
      fun L hL => ⟨hall L hL, by rw [(h.layers L hL).disp, hall L hL]; rfl⟩,
      natSum_full_blocks h hall⟩

theorem reachable_inv {c : Transport.Cfg} (hwf : c.WF) (hh : c.honest = true)
    {s : TransportPipeline} (hr : (sys c).Reachable s) : Inv c s :=
  (sys c).reachable_induction (inv_init c hwf) (fun _ _ _ hi hs => step_inv hwf hh hi hs) hr

theorem reachable_unregistered_inv {c : Transport.Cfg} (hwf : c.WF) (hh : c.honest = true)
    {s : TransportPipeline} (hr : (sysUnregistered c).Reachable s) : Inv c s :=
  (sysUnregistered c).reachable_induction (inv_initUnregistered c hwf)
    (fun _ _ _ hi hs => step_inv hwf hh hi hs) hr

/-- Main safety theorem: with honest senders and a well-formed config, every
reachable state lifts `Pipeline.Safe`, discharges `OnceDispatched` and
`NetworkSound`, and guarantees all chunks landed and exact block accounting on
`done_recving`. -/
theorem reachable_safe {c : Transport.Cfg} (hwf : c.WF) (hh : c.honest = true)
    {s : TransportPipeline} (hr : (sys c).Reachable s) : Safe c s :=
  inv_safe hwf (reachable_inv hwf hh hr)

theorem reachable_unregistered_safe {c : Transport.Cfg} (hwf : c.WF) (hh : c.honest = true)
    {s : TransportPipeline} (hr : (sysUnregistered c).Reachable s) : Safe c s :=
  inv_safe hwf (reachable_unregistered_inv hwf hh hr)

/-! ## Progress and `NoOpLeak` (unconditional) -/

/-- Events forwarded unconditionally to `Pipeline.step`. -/
def isDirectPipeEv : Pipeline.Ev → Bool
  | .land _ => false
  | _ => true

theorem step_pipe_direct {s : TransportPipeline} {pe : Pipeline.Ev} {p' : Pipeline}
    (hd : isDirectPipeEv pe = true) (hp : Pipeline.step s.pipe pe = some p') :
    step s (.pipe pe) = some { s with pipe := p' } := by
  cases pe with
  | land _ => simp [isDirectPipeEv] at hd
  | _ => simp [step, pipeStep, hp]

private theorem direct_of_step_change {p p' : Pipeline} {pe : Pipeline.Ev}
    (hp : Pipeline.step p pe = some p')
    (hchg : p'.send ≠ p.send ∨ p'.recv ≠ p.recv) :
    isDirectPipeEv pe = true := by
  cases pe with
  | land l =>
    simp only [Pipeline.step, Pipeline.land] at hp
    (repeat' split at hp) <;> cases hp
    rcases hchg with h | h <;> exact absurd rfl h
  | _ => rfl

private theorem isDirectPipeEv_finalizeEvs {p : Pipeline} {pe : Pipeline.Ev}
    (hmem : pe ∈ Pipeline.finalizeEvs p) : isDirectPipeEv pe = true := by
  simp only [Pipeline.finalizeEvs, List.mem_append] at hmem
  rcases hmem with (h1 | h2) | h3
  · split at h1 <;> simp_all [isDirectPipeEv]
  · split at h2 <;> simp_all [isDirectPipeEv]
  · split at h3 <;> simp_all [isDirectPipeEv]

private theorem runFrom_pipe_direct {c : Transport.Cfg} :
    ∀ (evs : List Pipeline.Ev) {s : TransportPipeline} {p' : Pipeline},
      (∀ pe ∈ evs, isDirectPipeEv pe = true) →
      (Pipeline.sys c.numLayers).runFrom s.pipe evs = some p' →
      (sys c).runFrom s (evs.map Ev.pipe) = some { s with pipe := p' }
  | [], _, _, _, hr => by
    simp only [System.runFrom, List.foldlM_nil] at hr
    cases hr
    rfl
  | pe :: evs, s, p', hall, hr => by
    simp only [System.runFrom, Pipeline.sys, List.foldlM_cons] at hr
    cases hp : Pipeline.step s.pipe pe with
    | none => simp [hp] at hr
    | some p₁ =>
      have hr' : (Pipeline.sys c.numLayers).runFrom p₁ evs = some p' := by
        simpa [System.runFrom, Pipeline.sys, hp] using hr
      have hs := step_pipe_direct (s := s) (hall pe (List.mem_cons_self ..)) hp
      have htail := runFrom_pipe_direct (c := c) evs (s := { s with pipe := p₁ })
        (fun e he => hall e (List.mem_cons_of_mem _ he)) hr'
      simp only [System.runFrom, sys, List.map_cons, List.foldlM_cons, hs]
      simpa [System.runFrom, sys] using htail

theorem inv_pipe_can_settle (c : Transport.Cfg) {s : TransportPipeline} (hinv : Pipeline.Inv s.pipe) :
    ∃ evs s', (sys c).runFrom s evs = some s' ∧
      s'.pipe.send.life.done = true ∧ s'.pipe.send.life.hasStaging = false ∧
      s'.pipe.recv.life.done = true ∧ s'.pipe.recv.life.hasStaging = false ∧
      s'.pipe.send.published ≠ none ∧ s'.pipe.recv.published ≠ none ∧
      s'.pipe.reclaimed = true := by
  have hcS : Pipeline.step s.pipe (.send .cancel) =
      some { s.pipe with send := s.pipe.send.finish false } := rfl
  let s₁ : TransportPipeline := { s with pipe := { s.pipe with send := s.pipe.send.finish false } }
  have hs₁ : step s (.pipe (.send .cancel)) = some s₁ :=
    step_pipe_direct (by rfl) hcS
  have hinv₁ : Pipeline.Inv s₁.pipe := Pipeline.step_inv hinv hcS
  have hcR : Pipeline.step s₁.pipe (.recv .cancel) =
      some { s₁.pipe with recv := { s₁.pipe.recv with life := s₁.pipe.recv.life.finishLocked false } } := rfl
  let s₂ : TransportPipeline :=
    { s₁ with pipe := { s₁.pipe with recv := { s₁.pipe.recv with life := s₁.pipe.recv.life.finishLocked false } } }
  have hs₂ : step s₁ (.pipe (.recv .cancel)) = some s₂ :=
    step_pipe_direct (by rfl) hcR
  have hinv₂ : Pipeline.Inv s₂.pipe := Pipeline.step_inv hinv₁ hcR
  have hdrS₂ : s₂.pipe.send.life.draining = true :=
    hinv.send.life.finishOnceLocked_draining false
  have hdrR₂ : s₂.pipe.recv.life.draining = true := by simp [s₂]
  obtain ⟨evs_d, s_d, hrd, ⟨hinv_d, _, _⟩, hdS, hdR⟩ :=
    (sys c).settles_of_rank
      (Inv := fun t => Pipeline.Inv t.pipe ∧ t.pipe.send.life.draining = true ∧
        t.pipe.recv.life.draining = true)
      (Done := fun t => t.pipe.send.life.done = true ∧ t.pipe.recv.life.done = true)
      (fun t => Pipeline.drainRank t.pipe)
      (fun t ⟨hi, hdrS, hdrR⟩ hnd => by
        cases hndS : t.pipe.send.life.done
        · obtain ⟨pe, p₁, hp₁, hdrS₁, hrecvEq, hlt⟩ := Pipeline.drain_send_step hi hdrS hndS
          have hchg : p₁.send ≠ t.pipe.send := by
            intro heq; rw [heq] at hlt; exact Nat.lt_irrefl _ hlt
          have hdir := direct_of_step_change hp₁ (Or.inl hchg)
          refine ⟨.pipe pe, { t with pipe := p₁ }, step_pipe_direct hdir hp₁,
            ⟨Pipeline.step_inv hi hp₁, hdrS₁, hrecvEq ▸ hdrR⟩, ?_⟩
          dsimp only [Pipeline.drainRank]; rw [hrecvEq]; omega
        · cases hndR : t.pipe.recv.life.done
          · obtain ⟨pe, p₁, hp₁, hdrR₁, hsendEq, hlt⟩ := Pipeline.drain_recv_step hi hdrR hndR
            have hchg : p₁.recv ≠ t.pipe.recv := by
              intro heq; rw [heq] at hlt; exact Nat.lt_irrefl _ hlt
            have hdir := direct_of_step_change hp₁ (Or.inr hchg)
            refine ⟨.pipe pe, { t with pipe := p₁ }, step_pipe_direct hdir hp₁,
              ⟨Pipeline.step_inv hi hp₁, hsendEq ▸ hdrS, hdrR₁⟩, ?_⟩
            dsimp only [Pipeline.drainRank]; rw [hsendEq]; omega
          · exact absurd ⟨hndS, hndR⟩ hnd)
      ⟨hinv₂, hdrS₂, hdrR₂⟩
  have hstS : s_d.pipe.send.life.hasStaging = false := by
    rw [hinv_d.send.life.staging, hdS]; rfl
  have hstR : s_d.pipe.recv.life.hasStaging = false := by
    rw [hinv_d.recv.life.staging, hdR]; rfl
  obtain ⟨p', hrf, hdS', hstS', hdR', hstR', hpubS', hpubR', hrec'⟩ :
      ∃ p', (Pipeline.sys c.numLayers).runFrom s_d.pipe (Pipeline.finalizeEvs s_d.pipe) = some p' ∧
        p'.send.life.done = true ∧ p'.send.life.hasStaging = false ∧
        p'.recv.life.done = true ∧ p'.recv.life.hasStaging = false ∧
        p'.send.published ≠ none ∧ p'.recv.published ≠ none ∧ p'.reclaimed = true := by
    cases hpS : s_d.pipe.send.published <;> cases hpR : s_d.pipe.recv.published <;>
      cases hrec : s_d.pipe.reclaimed <;>
      simp [Pipeline.finalizeEvs, System.runFrom, Pipeline.sys, Pipeline.step,
        Pipeline.sendStep, Pipeline.recvStep, Send.step, Send.publish, Recv.step,
        Recv.publish, Pipeline.reclaim, hdS, hstS, hdR, hstR, hpS, hpR, hrec]
  have hrf' : (sys c).runFrom s_d ((Pipeline.finalizeEvs s_d.pipe).map Ev.pipe) =
      some { s_d with pipe := p' } :=
    runFrom_pipe_direct (Pipeline.finalizeEvs s_d.pipe)
      (fun _ hmem => isDirectPipeEv_finalizeEvs hmem) hrf
  have hr_cancel : (sys c).runFrom s [.pipe (.send .cancel), .pipe (.recv .cancel)] = some s₂ := by
    simp [System.runFrom, sys, hs₁, hs₂]
  exact ⟨[.pipe (.send .cancel), .pipe (.recv .cancel)] ++ evs_d ++
      (Pipeline.finalizeEvs s_d.pipe).map Ev.pipe,
    { s_d with pipe := p' },
    (sys c).runFrom_append _ _ ((sys c).runFrom_append _ _ hr_cancel hrd) hrf',
    hdS', hstS', hdR', hstR', hpubS', hpubR', hrec'⟩

theorem reachable_can_settle {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sys c).Reachable s) :
    ∃ evs s', (sys c).runFrom s evs = some s' ∧
      s'.pipe.send.life.done = true ∧ s'.pipe.send.life.hasStaging = false ∧
      s'.pipe.recv.life.done = true ∧ s'.pipe.recv.life.hasStaging = false ∧
      s'.pipe.send.published ≠ none ∧ s'.pipe.recv.published ≠ none ∧
      s'.pipe.reclaimed = true :=
  inv_pipe_can_settle c (Pipeline.reachable_inv (reachable_pipe hr))

theorem reachable_unregistered_can_settle {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sysUnregistered c).Reachable s) :
    ∃ evs s', (sysUnregistered c).runFrom s evs = some s' ∧
      s'.pipe.send.life.done = true ∧ s'.pipe.send.life.hasStaging = false ∧
      s'.pipe.recv.life.done = true ∧ s'.pipe.recv.life.hasStaging = false ∧
      s'.pipe.send.published ≠ none ∧ s'.pipe.recv.published ≠ none ∧
      s'.pipe.reclaimed = true :=
  inv_pipe_can_settle c (Pipeline.reachable_unregistered_inv (reachable_unregistered_pipe hr))

theorem reachable_can_handoff {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sys c).Reachable s) :
    ∃ evs s', (sys c).runFrom s evs = some s' ∧ Pipeline.HandedOff s'.pipe := by
  obtain ⟨evs, s', hrun, _, hstS, _, hstR, hpubS, hpubR, _⟩ := reachable_can_settle hr
  exact ⟨evs, s', hrun, hstS, hstR, hpubS, hpubR⟩

private theorem isDirectPipeEv_drainEvents {n : Nat} {pe : Pipeline.Ev}
    (hmem : pe ∈ Pipeline.drainEvents n) : isDirectPipeEv pe = true := by
  simp only [Pipeline.drainEvents, List.mem_append, List.mem_cons, List.mem_flatMap,
    List.mem_range, List.not_mem_nil, or_false] at hmem
  rcases hmem with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) |
      ⟨_, _, rfl | rfl | rfl | rfl⟩ <;> rfl

/-- Every unit of `in_flight_` on either session has an enabled direct pipeline
event that advances or retires it — no stuttering deadlock can trap `in_flight_`. -/
theorem reachable_noOpLeak {c : Transport.Cfg} {s : TransportPipeline}
    (hr : (sys c).Reachable s) :
    (0 < s.pipe.send.life.inFlight ∨ 0 < s.pipe.recv.life.inFlight) →
      ∃ e ∈ (Pipeline.drainEvents s.pipe.numLayers).map Ev.pipe, (step s e).isSome = true := by
  intro hif
  obtain ⟨pe, hmem, hsome⟩ := Pipeline.inv_noOpLeak (Pipeline.reachable_inv (reachable_pipe hr)) hif
  obtain ⟨p', hp'⟩ := Option.isSome_iff_exists.mp hsome
  exact ⟨.pipe pe, List.mem_map.mpr ⟨pe, hmem, rfl⟩,
    by rw [step_pipe_direct (isDirectPipeEv_drainEvents hmem) hp']; rfl⟩

/-! ## Executable replay traces -/

/-- Shared 12-event prefix delivering layer 0 onto `pipe.wire[0]` and opening
a receive push lease (`pipe.recv.pushes = 1`). -/
private def deliverLayer0Evs : List Ev :=
  [.pipe (.send .beginPull),
   .pipe (.recv (.pullReply true)),
   .pipe (.send .start),
   .pipe (.send .d2hBegin),
   .pipe (.send (.d2hIssue true)),
   .pipe (.d2hReady 0),
   .pipe (.send .d2hEnd),
   .pipe (.send (.wake true)),
   .pipe (.send .h2hIssue),
   .pipe (.h2hDone 0 true),
   .pipe (.send .sendNext),
   .pipe (.recv .pushBegin)]

/-- 2-layer, 1-sender, 2-stream/layer chunk-count transfer (`blocksPerStream = 3`):
chunk 0 stutters (`landedL[0] = false`, `h2dBegin 0` blocked), chunk 1 lands layer 0,
and the transfer publishes `Pipeline.good 2` with `blocks = 12 = c.target` and
retired `layer_progress_` entries. -/
theorem trace_chunk_count_multi_stream :
    let c : Transport.Cfg :=
      { numLayers := 2, numSenders := 1, numStreams := 2, blocksPerStream := 3,
        declared := false, honest := true }
    let prefixEvs : List Ev := deliverLayer0Evs ++ [.streamChunk 0 0]
    let tailEvs : List Ev :=
      [.streamChunk 0 0,
       .pipe (.h2dBegin 0),
       .pipe (.h2dIssue 0 true),
       .pipe (.recv .netAccount),
       .pipe (.h2dReady 0),
       .pipe (.recv (.h2dDone true)),
       .pipe (.send .d2hBegin),
       .pipe (.send (.d2hIssue true)),
       .pipe (.d2hReady 1),
       .pipe (.send .d2hEnd),
       .pipe (.send (.wake true)),
       .pipe (.send .h2hIssue),
       .pipe (.h2hDone 1 true),
       .pipe (.send .sendNext),
       .streamChunk 1 0,
       .streamChunk 1 0,
       .pipe (.recv .pushEnd),
       .pipe (.h2dBegin 1),
       .pipe (.h2dIssue 1 true),
       .pipe (.recv .netAccount),
       .pipe (.h2dReady 1),
       .pipe (.recv (.h2dDone true)),
       .pipe (.recv .publish),
       .pipe (.send .publish)]
    (∃ s₁, (sys c).run prefixEvs = some s₁ ∧
      s₁.pipe.landedL[0]? = some false ∧
      s₁.blocks = 3 ∧
      step s₁ (.pipe (.h2dBegin 0)) = none) ∧
    (∃ s₂, (sys c).run (prefixEvs ++ tailEvs) = some s₂ ∧
      s₂.pipe.recv.published = some true ∧
      s₂.pipe.decodeHbm = Pipeline.good 2 ∧
      s₂.pipe.recv.layersAccounted = 2 ∧
      s₂.blocks = c.target ∧
      s₂.layers.all (fun L => L.entry.isNone) = true) := by
  decide

/-- 1-layer, 2-sender, 2-stream/sender sender-declared transfer:
the first 3 chunks stutter with `landedL[0] = false` and `h2dBegin 0` blocked;
the 4th chunk fires `land 0` and completes to `decodeHbm = [.kv 0]`. -/
theorem trace_sender_declared_multi_sender :
    let c : Transport.Cfg :=
      { numLayers := 1, numSenders := 2, numStreams := 2, blocksPerStream := 1,
        declared := true, honest := true }
    let prefixEvs : List Ev :=
      deliverLayer0Evs ++ [.streamChunk 0 0, .streamChunk 0 1, .streamChunk 0 0]
    let tailEvs : List Ev :=
      [.streamChunk 0 1,
       .pipe (.recv .pushEnd),
       .pipe (.h2dBegin 0),
       .pipe (.h2dIssue 0 true),
       .pipe (.h2dReady 0),
       .pipe (.recv (.h2dDone true)),
       .pipe (.recv .publish),
       .pipe (.send .publish)]
    (∃ s₁, (sys c).run prefixEvs = some s₁ ∧
      s₁.pipe.landedL[0]? = some false ∧
      s₁.blocks = 3 ∧
      step s₁ (.pipe (.h2dBegin 0)) = none) ∧
    (∃ s₂, (sys c).run (prefixEvs ++ tailEvs) = some s₂ ∧
      s₂.pipe.recv.published = some true ∧
      s₂.pipe.decodeHbm = [.kv 0] ∧
      s₂.blocks = c.target) := by
  decide

/-- Dishonest sender over-delivery (`honest = false`, `declared = true`):
sender 0's second chunk is rejected and cancels `pipe.recv` without adding blocks. -/
theorem trace_dishonest_overdelivery_cancels :
    let c : Transport.Cfg :=
      { numLayers := 1, numSenders := 2, numStreams := 1, blocksPerStream := 2,
        declared := true, honest := false }
    let evs : List Ev := deliverLayer0Evs ++ [.streamChunk 0 0, .streamChunk 0 0]
    ∃ s, (sys c).run evs = some s ∧
      s.pipe.recv.life.draining = true ∧
      s.pipe.recv.life.statusOk = false ∧
      s.blocks = 2 := by
  decide

/-- Raw `Pipeline.land` is rejected even with an open push and non-blank wire,
forcing layer landings through `streamChunk`. -/
theorem trace_raw_land_rejected :
    let c : Transport.Cfg :=
      { numLayers := 1, numSenders := 1, numStreams := 2, blocksPerStream := 3,
        declared := false, honest := true }
    let evs : List Ev := deliverLayer0Evs ++ [.streamChunk 0 0]
    ∃ s, (sys c).run evs = some s ∧
      step s (.pipe (.land 0)) = none := by
  decide

/-- Dishonest chunk-count mutant (`declared = false`, `honest = false`):
duplicate chunks on layer 0 drive `blocks` to `c.target` while layer 1 never
landed, violating `NetworkSound` (and showing `honest = true` is required for
`reachable_safe`). -/
theorem trace_dishonest_chunk_violates_networkSound :
    let c : Transport.Cfg :=
      { numLayers := 2, numSenders := 1, numStreams := 2, blocksPerStream := 1,
        declared := false, honest := false }
    let evs : List Ev :=
      deliverLayer0Evs ++
        [.streamChunk 0 0, .streamChunk 0 0, .streamChunk 0 0, .streamChunk 0 0]
    ∃ s, (sys c).run evs = some s ∧
      s.blocks = c.target ∧
      s.pipe.landedL[1]? = some false ∧
      step s (.pipe (.h2dBegin 1)) = none := by
  decide

end TransportPipeline

end TpuSyncVerify.Transfer.PrefillDecode

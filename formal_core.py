"""Lean-native semantic projection; no Python parser of Lean pretty printing."""

LEAN_CORE = r"""
open Lean Meta Elab Tactic
namespace Structologics

-- An object-level calculus is a judgement type and an arbitrary inference relation.
-- The ambient Lean kernel is the fixed metatheory.
inductive Derives {J : Type u} (rule : List J → J → Prop) : J → Prop where
  | step (premises : List J) (conclusion : J) :
      rule premises conclusion →
      (∀ p, p ∈ premises → Derives rule p) →
      Derives rule conclusion

structure ObjectTheory (J : Type u) where
  rule : List J → J → Prop

def ObjectTheory.Provable {J : Type u} (T : ObjectTheory J) (j : J) : Prop :=
  Derives T.rule j

-- A translation preserves each primitive inference. Preservation of
-- arbitrary finite derivations follows by induction, not by neural score.
structure TheoryMorphism {J : Type u} {K : Type v}
    (T : ObjectTheory J) (U : ObjectTheory K) where
  map : J → K
  preserves : ∀ ps j, T.rule ps j → U.rule (ps.map map) (map j)

theorem TheoryMorphism.transport {J : Type u} {K : Type v}
    {T : ObjectTheory J} {U : ObjectTheory K}
    (F : TheoryMorphism T U) {j : J} (d : T.Provable j) :
    U.Provable (F.map j) := by
  unfold ObjectTheory.Provable at d ⊢
  induction d with
  | step ps conclusion hr hd ih =>
    apply Derives.step (ps.map F.map) (F.map conclusion) (F.preserves ps conclusion hr)
    intro k hk
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hk
    exact ih p hp

-- A semantic model must preserve every primitive rule. A countermodel
-- is useful only relative to that explicit soundness obligation.
structure TheoryModel {J : Type u} (T : ObjectTheory J) where
  holds : J → Prop
  sound : ∀ ps j, T.rule ps j → (∀ p, p ∈ ps → holds p) → holds j

theorem TheoryModel.soundness {J : Type u} {T : ObjectTheory J}
    (M : TheoryModel T) {j : J} (d : T.Provable j) : M.holds j := by
  unfold ObjectTheory.Provable at d
  induction d with
  | step ps conclusion hr hd ih =>
    exact M.sound ps conclusion hr ih

theorem TheoryModel.refutation {J : Type u} {T : ObjectTheory J}
    (M : TheoryModel T) {j : J} (h : ¬ M.holds j) : ¬ T.Provable j :=
  fun d => h (M.soundness d)

structure ExportState where
  seen : Std.HashMap Expr Nat := {}
  nodes : Array Json := #[]

partial def exportExpr (e : Expr) : StateM ExportState Nat := do
  if let some i := (← get).seen.get? e then
    return i
  let (kind, label, children) ← match e with
    | .bvar i => pure ("bvar", toString i, #[])
    | .fvar i => pure ("fvar", reprStr i.name, #[])
    | .mvar i => pure ("mvar", reprStr i.name, #[])
    | .sort l => pure ("sort", reprStr l, #[])
    | .const n ls => pure ("const", toString n ++ ":" ++ reprStr ls, #[])
    | .app f x => pure ("app", "", #[f,x])
    | .lam n t b bi => pure ("lam", reprStr n ++ ":" ++ reprStr bi, #[t,b])
    | .forallE n t b bi => pure ("forall", reprStr n ++ ":" ++ reprStr bi, #[t,b])
    | .letE n t v b nd => pure ("let", reprStr n ++ ":" ++ toString nd, #[t,v,b])
    | .lit l => pure ("lit", reprStr l, #[])
    | .mdata _ b => pure ("mdata", "", #[b])
    | .proj n i b => pure ("proj", reprStr n ++ ":" ++ toString i, #[b])
  let cs ← children.mapM exportExpr
  let s ← get
  let i := s.nodes.size
  set { s with seen := s.seen.insert e i, nodes := s.nodes.push (Json.arr #[toJson kind,toJson label,toJson cs]) }
  return i

elab "sl_observe" : tactic => do
  let mut st : ExportState := {}
  let mut roots : Array Nat := #[]
  let mut locals : Array String := #[]
  for goal in ← getGoals do
    let (typ, decls) ← goal.withContext do
      let typ ← instantiateMVars (← goal.getType)
      let mut decls : Array (String × String × Expr × Option Expr) := #[]
      for d in ← getLCtx do
        if !d.isImplementationDetail then
          let t ← instantiateMVars d.type
          let v ← d.value?.mapM instantiateMVars
          decls := decls.push (toString d.userName, reprStr d.fvarId.name, t, v)
      pure (typ,decls)
    let (target,next) := (exportExpr typ).run st
    st := next
    let mut context : Array Nat := #[target]
    for (name,id,t,v) in decls do
      let (ti,next) := (exportExpr t).run st
      st := next
      let mut children := #[ti]
      if let some v := v then
        let (vi,next) := (exportExpr v).run st
        st := next
        children := children.push vi
      let li := st.nodes.size
      st := {st with nodes := st.nodes.push (Json.arr #[toJson "local",toJson (name ++ ":" ++ id),toJson children])}
      context := context.push li
      if roots.isEmpty then
        locals := locals.push name
    let gi := st.nodes.size
    st := {st with nodes := st.nodes.push (Json.arr #[toJson "goal",toJson (reprStr goal.name),toJson context])}
    roots := roots.push gi
  let payload := Json.mkObj [("nodes",toJson st.nodes),("roots",toJson roots),("locals",toJson locals)]
  logInfo m!"SLGRAPH:{payload.compress}"

-- Execute an action and project the resulting active proof state in one
-- native REPL request. The replay certificate retains the original tactic.
elab "sl_step " action:tactic : tactic => do
  evalTactic action
  if !(← getGoals).isEmpty then
    evalTactic (← `(tactic| sl_observe))

-- Read only requested declarations using Lean's environment authority.
-- The graph represents the type and optionally the body; no global library scan.
elab "#sl_export " name:ident : command => do
  let env ← getEnv
  let some info := env.find? name.getId
    | throwError "unknown declaration {name.getId}"
  let (ti, st) := (exportExpr info.type).run {}
  let mut state := st
  let mut children := #[ti]
  if let some value := info.value? (allowOpaque := true) then
    let (vi, next) := (exportExpr value).run state
    state := next
    children := children.push vi
  let root := state.nodes.size
  let nodes := state.nodes.push (Json.arr #[toJson "declaration",toJson (toString info.name),toJson children])
  let payload := Json.mkObj [("nodes",toJson nodes),("roots",toJson #[root]),("locals",toJson (#[] : Array String))]
  logInfo m!"SLGRAPH:{payload.compress}"

-- Generalization is a conjecture constructor, not a new axiom. The caller
-- must prove the resulting proposition using the same research executor.
-- Only closed source expressions may become fresh parameters; Lean manages
-- binder substitution and the elaboration of the resulting theorem type.
elab "sl_abstract " name:ident index:num : term => do
  let info ← getConstInfo name.getId
  let (_, st) := (exportExpr info.type).run {}
  let some i := index.raw.isNatLit?
    | throwError "expected a native expression index"
  let some (part, _) := st.seen.toList.find? (fun p => p.2 == i)
    | throwError "unknown native expression index"
  if part.hasLooseBVars || part.hasFVar || part.hasMVar then
    throwError "abstraction requires a closed expression"
  let typ ← inferType part
  withLocalDeclD `sl_parameter typ fun x => do
    let body := info.type.replace fun e => if e == part then some x else none
    mkForallFVars #[x] body

end Structologics
"""


# Reuse exportExpr and its interning state; no separate expression serializer.
CATALOG_CORE = r"""
open Lean Elab Command
namespace Structologics

elab "#sl_catalog " path:str : command => do
  let env ← getEnv
  let handle ← liftIO <| IO.FS.Handle.mk (System.FilePath.mk path.getString) .write
  let mut st : ExportState := {}
  for (name, info) in env.constants.toList do
    let start := st.nodes.size
    let (typ, next) := (exportExpr info.type).run st
    st := next
    let mut value : Option Nat := none
    -- Import definitional content, not human theorem proof trajectories.
    if let .defnInfo d := info then
      let (i, next) := (exportExpr d.value).run st
      st := next
      value := some i
    let payload := Json.mkObj [
      ("name", toJson (toString name)),
      ("type", toJson typ),
      ("value", toJson value),
      ("start", toJson start),
      ("nodes", Json.arr (st.nodes.extract start st.nodes.size))]
    liftIO <| handle.putStrLn payload.compress
  liftIO handle.flush
  logInfo m!"SL_CATALOG_COMPLETE:{st.nodes.size}"

end Structologics
"""

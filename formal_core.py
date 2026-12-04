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
  -- Native constructor declarations, not a Python concept-specific grammar.
  let goal ← getMainGoal
  let (ctors, eliminable) ← goal.withContext do
    let env ← getEnv
    let target ← whnf (← goal.getType)
    let ctors := match target.getAppFn with
      | .const name _ =>
        match env.find? name with
        | some (.inductInfo info) => info.ctors
        | _ => []
      | _ => []
    let mut eliminable : Array String := #[]
    for d in ← getLCtx do
      if !d.isImplementationDetail then
        if let .const name _ := (← instantiateMVars d.type).getAppFn then
          if let some (.inductInfo _) := env.find? name then
            eliminable := eliminable.push (toString d.userName)
    pure (ctors, eliminable)
  for name in ctors do
    let info ← getConstInfo name
    let (ti, next) := (exportExpr info.type).run st
    st := next
    let di := st.nodes.size
    let pi := di + 1
    let nodes := st.nodes.push (Json.arr #[toJson "declaration",toJson (toString name),toJson #[ti]])
    st := {st with nodes := nodes.push (Json.arr #[toJson "premise",toJson (toString name),toJson #[di]])}
    roots := roots.push pi
  let payload := Json.mkObj [("nodes",toJson st.nodes),("roots",toJson roots),("locals",toJson locals),("eliminable",toJson eliminable)]
  logInfo m!"SLGRAPH:{payload.compress}"

-- Exact local-reference term: native context order, not user-name matching.
elab "sl_local " n:num : term => do
  let some i := n.raw.isNatLit? | throwError "expected local index"
  let mut j := 0
  for decl in (← getLCtx) do
    if !decl.isImplementationDetail then
      if j == i then
        return mkFVar decl.fvarId
      j := j + 1
  throwError "unknown scoped local index"

private def curriculumQuestion (params : Array Expr) (typ : Expr)
    (value : Option Expr := none) : MetaM Json := do
  let closedType ← mkForallFVars params typ
  let render (e : Expr) := withOptions (fun o => o.setBool `pp.fullNames true) (ppExpr e)
  let statement ← render closedType
  let prop ← isProp closedType
  let fields := [("statement", toJson statement.pretty),
                 ("intent", toJson (if prop then "prove" else "construct"))]
  match value with
  | none => return Json.mkObj fields
  | some value =>
    let closedValue ← mkLambdaFVars params value
    let witness ← render closedValue
    return Json.mkObj (fields ++ [("witness", toJson ("exact " ++ witness.pretty))])

-- The generator can export a proposed native proposition as a standalone
-- closed problem. Closing the actual telescope introduces no new axioms.
elab "sl_probe " name:ident " : " proposition:term : tactic => withMainContext do
  let prop ← Term.elabTerm proposition none
  Term.synthesizeSyntheticMVarsNoPostponing
  let prop ← instantiateMVars prop
  unless ← isProp prop do
    throwError "a mathematical conjecture must be a proposition"
  let mut params : Array Expr := #[]
  for decl in (← getLCtx) do
    if !decl.isImplementationDetail then
      params := params.push (mkFVar decl.fvarId)
  let question ← curriculumQuestion params prop
  evalTactic (← `(tactic| have $name : $proposition := ?_))
  logInfo m!"SLQUESTION:{question.compress}"

-- Proof/program-first task generation. The type of a generated term is the
-- new problem, and its closed term is an optional witnessed training trace.
-- Nothing is admitted to the library before independent native replay.
elab "sl_discover " name:ident " := " expression:term : tactic => withMainContext do
  let value ← Term.elabTerm expression none
  Term.synthesizeSyntheticMVarsNoPostponing
  let value ← instantiateMVars value
  let typ ← instantiateMVars (← inferType value)
  if value.hasMVar || typ.hasMVar then
    throwError "a generated witness must be complete"
  let mut params : Array Expr := #[]
  for decl in (← getLCtx) do
    if !decl.isImplementationDetail then
      params := params.push (mkFVar decl.fvarId)
  let question ← curriculumQuestion params typ (some value)
  evalTactic (← `(tactic| have $name := $expression))
  logInfo m!"SLQUESTION:{question.compress}"

-- Generate a new problem from an actual certified proof/definition subterm.
-- Opening the outer lambda telescope exposes its exact dependent context.
-- Only the question goes to the learner; the term is an optional witness.
elab "#sl_curriculum " name:ident seed:num : command => do
  Command.liftTermElabM do
    let info ← getConstInfo name.getId
    let some value := info.value? (allowOpaque := true)
      | return ()
    let some seed := seed.raw.isNatLit? | return ()
    lambdaTelescope value fun params body => do
      let (_, state) := (exportExpr body).run {}
      let candidates := (state.seen.toList.filter fun (e, _) =>
        !e.hasLooseBVars && !e.hasMVar && e.isApp && e != body).toArray
      if candidates.isEmpty then return ()
      let selected := candidates[seed % candidates.size]!.1
      let typ ← inferType selected
      let question ← curriculumQuestion params typ (some selected)
      logInfo m!"SLQUESTION:{question.compress}"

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

-- Generalization and proof transport share the same native substitution.
-- A candidate is a well-typed conjecture, never an additional axiom.
private partial def abstractOver (parts : Array Expr) (i : Nat)
    (subst : Std.HashMap Expr Expr) (params : Array Expr)
    (body : Expr) (isProof : Bool) : MetaM Expr := do
  if i == parts.size then
    let body := body.replace fun e => subst.get? e
    let result ← if isProof then mkLambdaFVars params body else mkForallFVars params body
    Lean.Meta.check result
    return result
  else
    let part := parts[i]!
    let typ ← inferType part
    let typ := typ.replace fun e => subst.get? e
    withLocalDeclD (Name.mkSimple s!"sl_parameter_{i}") typ fun x =>
      abstractOver parts (i+1) (subst.insert part x) (params.push x) body isProof

private def abstractDeclaration (name : Name) (indices : Array Nat)
    (isProof : Bool) : MetaM Expr := do
  let info ← getConstInfo name
  let (_, st) := (exportExpr info.type).run {}
  let byIndex := st.seen.toList.foldl
    (fun (m : Std.HashMap Nat Expr) p => m.insert p.2 p.1) {}
  let mut parts : Array Expr := #[]
  for i in indices do
    let some part := byIndex.get? i
      | throwError "unknown native expression index"
    if part.hasLooseBVars || part.hasFVar || part.hasMVar then
      throwError "abstraction requires a closed expression"
    parts := parts.push part
  let body ← if isProof then
      match info.value? (allowOpaque := true) with
      | some value => pure value
      | none => throwError "source has no proof or definition body"
    else pure info.type
  abstractOver parts 0 {} #[] body isProof

elab "sl_abstract " name:ident index:num rest:num* : term => do
  let indices ← (#[index] ++ rest).mapM fun n =>
    match n.raw.isNatLit? with
    | some i => pure i
    | none => throwError "expected a native expression index"
  abstractDeclaration name.getId indices false

elab "sl_lift " name:ident index:num rest:num* : term => do
  let indices ← (#[index] ++ rest).mapM fun n =>
    match n.raw.isNatLit? with
    | some i => pure i
    | none => throwError "expected a native expression index"
  abstractDeclaration name.getId indices true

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

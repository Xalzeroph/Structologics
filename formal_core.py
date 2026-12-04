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
  set { seen := s.seen.insert e i, nodes := s.nodes.push (Json.arr #[toJson kind,toJson label,toJson cs]) }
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

end Structologics
"""

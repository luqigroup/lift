import InputConvex
import KramersExitTime
import PreconditionedSteps
import ProbitPosterior
import ProjectedGradient
import Softplus
import StationaryDensity
import UpdateCovariance
import UpdateFactor

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let mods := #[`InputConvex, `KramersExitTime, `PreconditionedSteps, `ProbitPosterior,
    `ProjectedGradient, `Softplus, `StationaryDensity, `UpdateCovariance, `UpdateFactor]
  let mut n := 0
  let mut used : NameSet := {}
  for (c, i) in env.constants.toList do
    unless i matches .thmInfo _ do continue
    if c.isInternal then continue
    let some i := env.getModuleIdxFor? c | continue
    unless mods.contains env.header.moduleNames[i.toNat]! do continue
    n := n + 1
    for a in ← collectAxioms c do used := used.insert a
  logInfo m!"{n} theorems use the axioms {used.toList}"
  unless used.toList.all #[``propext, ``Classical.choice, ``Quot.sound].contains do
    throwError "non-standard axioms"

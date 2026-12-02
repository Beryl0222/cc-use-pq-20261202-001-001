import { BoundGraph } from "../graph/bind.js";
import { demand } from "../graph/wire.js";
import { digest } from "../ledger/digest.js";
import { tracePlan, verifyStats } from "../planning/audit.js";
import { Plan } from "../planning/plan.js";
import { runPlan } from "../planning/run.js";
import { compare, Tolerance } from "./compare.js";

function measures(plan: Plan, runtime: ReturnType<typeof runPlan>["stats"]) {
  return {
    planId: plan.id,
    tensorBytes: runtime.requiredBytes,
    workspaceBytes: runtime.scratchBytes,
    logicalPeakBytes: runtime.logicalPeakBytes,
    visits: runtime.visits,
    reusedWrites: runtime.reusedWrites,
    kernels: runtime.kernels,
  };
}

function changes(baseline: Plan, candidate: Plan) {
  const differences = [];
  if (baseline.events !== undefined || candidate.events !== undefined) {
    demand(baseline.events !== undefined && candidate.events !== undefined,
      "PLAN_MISMATCH", "经典计划与扩展事件计划不能直接比较步骤");
    const before = new Map(baseline.events.map((event, index) => [event.ref.id + "#" + event.ref.epoch, { event, index }]));
    for (const replacement of candidate.events) {
      const key = replacement.ref.id + "#" + replacement.ref.epoch;
      const original = before.get(key);
      demand(original !== undefined, "PLAN_MISMATCH", `两个计划执行了不同的物化事件 ${key}`);
      before.delete(key);
      const beforeCall = original.event.kind === "compute" ? original.event.call.kind : null;
      const afterCall = replacement.kind === "compute" ? replacement.call.kind : null;
      if (beforeCall !== afterCall || original.event.slot !== replacement.slot
        || original.event.visits !== replacement.visits) {
        differences.push({
          node: replacement.ref.id,
          epoch: replacement.ref.epoch,
          baseline: {
            kind: original.event.kind, kernel: beforeCall, slot: original.event.slot,
            workspaceBytes: original.event.kind === "compute" ? original.event.scratchBytes : 0,
          },
          candidate: {
            kind: replacement.kind, kernel: afterCall, slot: replacement.slot,
            workspaceBytes: replacement.kind === "compute" ? replacement.scratchBytes : 0,
          },
        });
      }
    }
    demand(before.size === 0, "PLAN_MISMATCH", "两个计划执行了不同的物化事件");
    return differences;
  }
  const before = new Map(baseline.steps.map(step => [step.id, step]));
  for (const replacement of candidate.steps) {
    const original = before.get(replacement.id);
    demand(original !== undefined, "PLAN_MISMATCH", "两个计划执行了不同的图值");
    before.delete(replacement.id);
    if (original.call.kind !== replacement.call.kind || original.slot !== replacement.slot
      || original.scratchBytes !== replacement.scratchBytes) {
      differences.push({
        node: replacement.id,
        baseline: { kernel: original.call.kind, slot: original.slot, workspaceBytes: original.scratchBytes },
        candidate: { kernel: replacement.call.kind, slot: replacement.slot, workspaceBytes: replacement.scratchBytes },
      });
    }
  }
  demand(before.size === 0, "PLAN_MISMATCH", "两个计划执行了不同的图值");
  return differences;
}

export function comparePlansOnInput(bound: BoundGraph, baseline: Plan, candidate: Plan, tolerance: Tolerance) {
  demand(baseline.id !== candidate.id, "PLAN_MISMATCH", "比较需要两个不同的计划登记");
  const baselineTrace = tracePlan(bound, baseline);
  const candidateTrace = tracePlan(bound, candidate);
  const a = runPlan(bound, baseline);
  const b = runPlan(bound, candidate);
  verifyStats(baselineTrace, a.stats);
  verifyStats(candidateTrace, b.stats);
  const differences = compare(b.outputs, a.outputs, tolerance);
  return {
    graphHash: baseline.graphHash,
    baseline: { ...measures(baseline, a.stats), outputsHash: digest(a.outputs) },
    candidate: { ...measures(candidate, b.stats), outputsHash: digest(b.outputs) },
    delta: {
      tensorBytes: b.stats.requiredBytes - a.stats.requiredBytes,
      workspaceBytes: b.stats.scratchBytes - a.stats.scratchBytes,
      visits: b.stats.visits - a.stats.visits,
    },
    changedSteps: changes(baseline, candidate),
    tolerance,
    matched: differences.every(result => result.failures === 0),
    differences,
  };
}

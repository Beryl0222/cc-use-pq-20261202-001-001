import { BoundGraph, BoundNode } from "../graph/bind.js";
import { byteWidth, count, sameShape, TensorSpec } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { Kernel, prepareKernel } from "../cpu/contract.js";
import { digest } from "../ledger/digest.js";
import { Plan, PlanEvent, ValueRef } from "./plan.js";
import { RuntimeStats } from "./run.js";

interface Allocation {
  tensor: TensorSpec;
  slot: number | null;
}

export interface TraceStep {
  id: string;
  kernel: Kernel;
  slot: number;
  occupancy: number;
  workspace: number;
  bytesAfterRelease: number;
  reused: boolean;
  visits: number;
  remainingValues: string[];
}

export interface PlanTrace {
  sourceBytes: number;
  arenaBytes: number;
  workspaceBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  retainedBytes: number;
  estimatedVisits: number;
  reusedWrites: number;
  steps: TraceStep[];
}

function size(tensor: TensorSpec): number {
  return count(tensor.shape) * byteWidth(tensor.dtype);
}

function references(plan: Omit<Plan, "id">): Map<string, number> {
  const uses = new Map<string, number>();
  for (const target of [...plan.steps.flatMap(step => step.args), ...Object.values(plan.outputs)]) {
    uses.set(target, (uses.get(target) ?? 0) + 1);
  }
  return uses;
}

function symbolsMatch(bound: BoundGraph, key: string, recorded: TensorSpec): boolean {
  const actual = bound.specs.get(key);
  return actual !== undefined && actual.dtype === recorded.dtype && sameShape(actual.shape, recorded.shape);
}

export function tracePlan(bound: BoundGraph, plan: Omit<Plan, "id">): PlanTrace | EventPlanTrace {
  if (plan.events !== undefined) {
    return traceEvents(bound, plan);
  }
  return traceClassicPlan(bound, plan);
}

export function traceClassicPlan(bound: BoundGraph, plan: Omit<Plan, "id">): PlanTrace {
  demand(plan.events === undefined, "PLAN", "经典计划追踪不能处理事件计划");
  demand(plan.graphHash === digest(bound.graph) && digest(bound.graph.outputs) === digest(plan.outputs),
    "PLAN", "计划追踪的输出与原图不符");
  const uses = references(plan);
  const sourceNames = new Set(plan.sources);
  demand(sourceNames.size === plan.sources.length
    && [...bound.sources.keys()].every(key => sourceNames.has(key) === uses.has(key)),
    "PLAN", "计划的图输入覆盖不符");
  const live = new Map<string, Allocation>();
  let sourceBytes = 0;
  for (const name of sourceNames) {
    const tensor = bound.sources.get(name);
    demand(tensor && uses.has(name), "PLAN", `${name} 无可核验的来源`);
    sourceBytes += size(tensor);
    live.set(name, { tensor, slot: null });
  }
  const slots = new Map(plan.slots.map(slot => [slot.id, slot]));
  demand(slots.size === plan.slots.length, "PLAN", "计划缓冲槽编号重复");
  const arenaBytes = [...slots.values()].reduce((sum, slot) => sum + slot.elements * byteWidth(slot.dtype), 0);
  const original = new Map(bound.nodes.map(({ node }) => [node.id, node]));
  const activeSlots = new Map<number, string>();
  const usedSlots = new Set<number>();
  const seenNodes = new Set<string>();
  let current = sourceBytes;
  let logicalPeakBytes = current;
  let workspaceBytes = 0;
  let estimatedVisits = 0;
  let reusedWrites = 0;
  const steps: TraceStep[] = [];

  for (const step of plan.steps) {
    const node = original.get(step.id);
    demand(node && !seenNodes.has(step.id) && uses.has(step.id)
      && node.args.length === step.args.length && node.args.every((arg, i) => arg === step.args[i])
      && symbolsMatch(bound, step.id, step.spec), "PLAN", `${step.id} 的算子或张量合同与原图不符`);
    seenNodes.add(step.id);
    const slot = slots.get(step.slot);
    demand(slot && slot.dtype === step.spec.dtype && slot.elements >= count(step.spec.shape),
      "PLAN", `${step.id} 的缓冲槽规格不足`);
    demand(!activeSlots.has(step.slot), "PLAN", `${step.id} 会覆盖仍在使用的 ${activeSlots.get(step.slot)}`);
    const reused = usedSlots.has(step.slot);
    if (reused) reusedWrites++;
    usedSlots.add(step.slot);
    activeSlots.set(step.slot, step.id);
    live.set(step.id, { tensor: step.spec, slot: step.slot });
    current += size(step.spec);
    const occupancy = current;
    workspaceBytes = Math.max(workspaceBytes, step.scratchBytes);
    logicalPeakBytes = Math.max(logicalPeakBytes, current + step.scratchBytes);
    estimatedVisits += step.visits;
    const released = new Set<string>();
    for (const arg of step.args) {
      const existing = live.get(arg);
      const remaining = (uses.get(arg) ?? 0) - 1;
      demand(existing && remaining >= 0 && arg !== step.id, "PLAN", `${step.id} 的输入 ${arg} 不可读`);
      uses.set(arg, remaining);
      if (remaining === 0) {
        current -= size(existing.tensor);
        live.delete(arg);
        released.add(arg);
        if (existing.slot !== null) activeSlots.delete(existing.slot);
      }
    }
    demand(released.size === step.release.length && step.release.every(arg => released.has(arg))
      && new Set(step.release).size === released.size, "PLAN", `${step.id} 的释放时机与消费者不符`);
    steps.push({
      id: step.id, kernel: step.call.kind, slot: step.slot, occupancy, workspace: step.scratchBytes,
      bytesAfterRelease: current, reused, visits: step.visits, remainingValues: [...live.keys()].sort(),
    });
  }
  const retained = new Set(Object.values(plan.outputs));
  demand(retained.size === live.size && [...retained].every(name => live.has(name)) && usedSlots.size === slots.size,
    "PLAN", "退出时保留的图值或槽不完整");
  const requiredBytes = sourceBytes + arenaBytes + workspaceBytes;
  demand(requiredBytes <= plan.config.budgetBytes && requiredBytes === plan.requiredBytes
    && sourceBytes === plan.sourceBytes && arenaBytes === plan.slotBytes && workspaceBytes === plan.scratchBytes
    && logicalPeakBytes === plan.logicalPeakBytes && estimatedVisits === plan.estimatedVisits,
    "PLAN", "追踪的容量或算子工作量与计划摘要不符");
  return {
    sourceBytes, arenaBytes, workspaceBytes, requiredBytes,
    logicalPeakBytes, retainedBytes: current, estimatedVisits, reusedWrites, steps,
  };
}

export function verifyStats(trace: PlanTrace | EventPlanTrace, stats: RuntimeStats): void {
  if (isEventTrace(trace)) {
    verifyEventStats(trace, stats);
    return;
  }
  demand(stats.requiredBytes === trace.requiredBytes && stats.sourceBytes === trace.sourceBytes
    && stats.slotBytes === trace.arenaBytes && stats.scratchBytes === trace.workspaceBytes
    && stats.logicalPeakBytes === trace.logicalPeakBytes && stats.retainedBytes === trace.retainedBytes
    && stats.visits === trace.estimatedVisits && stats.reusedWrites === trace.reusedWrites,
    "CORRUPT", "保存的运行总量与原计划的容量或访问证据不符");
  demand(Number.isFinite(stats.durationMs) && stats.durationMs >= 0
    && stats.steps.length === trace.steps.length, "CORRUPT", "运行计时或步骤数无效");
  const counts: RuntimeStats["kernels"] = {};
  for (const [i, planned] of trace.steps.entries()) {
    const ran = stats.steps[i];
    demand(ran.id === planned.id && ran.kernel === planned.kernel && ran.slot === planned.slot
      && ran.occupiedBytes === planned.occupancy && ran.scratchBytes === planned.workspace
      && ran.reused === planned.reused && ran.visits === planned.visits
      && Number.isFinite(ran.durationMs) && ran.durationMs >= 0 && ran.durationMs <= stats.durationMs,
    "CORRUPT", `步骤 ${planned.id} 的运行证据与计划不符`);
    counts[ran.kernel] = (counts[ran.kernel] ?? 0) + 1;
  }
  demand(digest(counts) === digest(stats.kernels), "CORRUPT", "运行内核计数与步骤记录不符");
}

interface LiveEntry {
  epoch: number;
  slot: number;
  spec: TensorSpec;
  permanent: boolean;
}

export interface EventTraceEntry {
  kind: "load" | "compute";
  id: string;
  epoch: number;
  slot: number;
  kernel: Kernel | null;
  recompute: boolean;
  occupancy: number;
  workspace: number;
  visits: number;
  reused: boolean;
  reads: ValueRef[];
  releases: ValueRef[];
  remainingValues: string[];
}

export interface EventPlanTrace {
  sourceBytes: number;
  arenaBytes: number;
  workspaceBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  retainedBytes: number;
  estimatedVisits: number;
  reusedWrites: number;
  recomputeVisits: number;
  reloadVisits: number;
  peakSlotBytes: number;
  eventSteps: EventTraceEntry[];
}

export function isEventTrace(trace: PlanTrace | EventPlanTrace): trace is EventPlanTrace {
  return (trace as EventPlanTrace).eventSteps !== undefined;
}

function refKey(ref: ValueRef): string {
  return `${ref.id}#${ref.epoch}`;
}

function traceEvents(bound: BoundGraph, plan: Omit<Plan, "id">): EventPlanTrace {
  const events: PlanEvent[] = plan.events!;
  demand(plan.graphHash === digest(bound.graph) && digest(bound.graph.outputs) === digest(plan.outputs),
    "PLAN", "计划追踪的输出与原图不符");
  const active = new Set([...Object.values(plan.outputs),
    ...events.flatMap(event => event.kind === "compute" ? event.args.map(ref => ref.id) : [])]);
  const sourceNames = new Set(plan.sources);
  demand([...bound.sources.keys()].every(key => sourceNames.has(key) === active.has(key)),
    "PLAN", "计划的图输入覆盖不符");
  const permanent = new Set(plan.permanentSources ?? []);
  const streamed = new Set(plan.streamedSources ?? []);
  demand(permanent.size + streamed.size === sourceNames.size
    && plan.sources.every(id => permanent.has(id) || streamed.has(id)),
    "PLAN", "扩展计划的输入驻留分类不完整");
  demand([...permanent].every(id => !streamed.has(id)), "PLAN", "同一输入不能同时常驻与流式");
  const outputValues = new Set(Object.values(plan.outputs));
  demand([...outputValues].every(id => !streamed.has(id)), "PLAN", "对外输出引用的输入必须常驻");
  const slots = new Map(plan.slots.map(slot => [slot.id, slot]));
  demand(slots.size === plan.slots.length, "PLAN", "计划缓冲槽编号重复");
  const arenaBytes = [...slots.values()].reduce((sum, slot) => sum + slot.elements * byteWidth(slot.dtype), 0);
  const nodeMap = new Map(bound.nodes.map(entry => [entry.node.id, entry]));
  const sourceBytes = [...permanent].reduce((total, id) => total + size(bound.sources.get(id)!), 0);
  demand(sourceBytes === plan.sourceBytes, "PLAN", "常驻输入字节与计划摘要不符");

  const live = new Map<string, LiveEntry>();
  for (const id of permanent) {
    const tensor = bound.sources.get(id);
    demand(tensor, "PLAN", `常驻来源 ${id} 无可核验的登记`);
    live.set(id, { epoch: 0, slot: -1, spec: tensor, permanent: true });
  }
  const slotOwners = new Map<number, string>();
  const usedSlots = new Set<number>();
  const primarySeen = new Set<string>();
  const seenRefs = new Set<string>();
  const trace: EventTraceEntry[] = [];
  let currentBytes = sourceBytes;
  let activeSlotBytes = 0;
  let peakSlotBytes = 0;
  let logicalPeakBytes = currentBytes;
  let workspaceBytes = 0;
  let estimatedVisits = 0;
  let recomputeVisits = 0;
  let reloadVisits = 0;
  let reusedWrites = 0;

  function checkSpec(key: string, recorded: TensorSpec): void {
    const actual = bound.specs.get(key);
    demand(actual !== undefined && actual.dtype === recorded.dtype
      && sameShape(actual.shape, recorded.shape), "PLAN", `${key} 的张量合同与原图不符`);
  }

  for (const event of events) {
    const slot = slots.get(event.slot);
    demand(slot && slot.dtype === event.spec.dtype && slot.elements >= count(event.spec.shape),
      "PLAN", `${refKey(event.ref)} 的缓冲槽规格不足`);
    demand(!slotOwners.has(event.slot), "PLAN",
      `${refKey(event.ref)} 会覆盖仍在使用的 ${slotOwners.get(event.slot)}`);
    demand(!seenRefs.has(refKey(event.ref)), "PLAN", `物化编号 ${refKey(event.ref)} 重复`);
    seenRefs.add(refKey(event.ref));
    checkSpec(event.ref.id, event.spec);
    const reused = usedSlots.has(event.slot);
    if (reused) reusedWrites++;
    usedSlots.add(event.slot);
    slotOwners.set(event.slot, event.ref.id);
    activeSlotBytes += slot.elements * byteWidth(slot.dtype);

    let reads: ValueRef[] = [];
    let eventScratch = 0;
    if (event.kind === "load") {
      demand(streamed.has(event.ref.id) && event.ref.epoch >= 0 && bound.sources.has(event.ref.id),
        "PLAN", `装入事件 ${refKey(event.ref)} 未获准流式或不是登记输入`);
      demand(event.bytes === size(event.spec) && event.visits === count(event.spec.shape),
        "PLAN", `装入事件 ${refKey(event.ref)} 的访问量与输入形状不符`);
      const prior = live.has(event.ref.id);
      demand(event.ref.epoch === 0 ? !prior && !primarySeen.has(event.ref.id)
        : prior === false && event.ref.epoch >= 1,
        "PLAN", `装入事件 ${refKey(event.ref)} 的编号与驻留状态不符`);
      if (event.ref.epoch === 0) primarySeen.add(event.ref.id);
      reloadVisits += event.visits;
      estimatedVisits += event.visits;
      currentBytes += event.bytes;
      live.set(event.ref.id, { epoch: event.ref.epoch, slot: event.slot, spec: event.spec, permanent: false });
    } else {
      const boundNode: BoundNode | undefined = nodeMap.get(event.ref.id);
      demand(boundNode, "PLAN", `计算事件 ${refKey(event.ref)} 在原图中不存在`);
      demand(boundNode.node.args.length === event.args.length
        && boundNode.node.args.every((arg, i) => arg === event.args[i].id),
        "PLAN", `计算事件 ${refKey(event.ref)} 的参数与原图不符`);
      const expectedCall = prepareKernel(boundNode, plan.config.kernels);
      if (plan.config.kernels !== "auto") {
        demand(digest(expectedCall) === digest(event.call),
          "PLAN", `计算事件 ${refKey(event.ref)} 的内核选择与合同不符`);
      } else {
        demand(event.call.kind === expectedCall.kind,
          "PLAN", `计算事件 ${refKey(event.ref)} 的内核种类不受合同允许`);
      }
      reads = event.args.map(ref => ({ ...ref }));
      for (const ref of reads) {
        const entry = live.get(ref.id);
        demand(entry && entry.epoch === ref.epoch, "PLAN",
          `消费者 ${refKey(event.ref)} 读取的 ${refKey(ref)} 不在场`);
      }
      if (!event.recompute) {
        demand(event.ref.epoch === 0 && !primarySeen.has(event.ref.id),
          "PLAN", `图值 ${event.ref.id} 的首次计算不唯一`);
        primarySeen.add(event.ref.id);
      } else {
        demand(event.ref.epoch >= 1 && primarySeen.has(event.ref.id),
          "PLAN", `重算 ${refKey(event.ref)} 缺少对应的首次计算`);
        recomputeVisits += event.visits;
      }
      estimatedVisits += event.visits;
      eventScratch = event.scratchBytes;
      workspaceBytes = Math.max(workspaceBytes, eventScratch);
      currentBytes += size(event.spec);
      live.set(event.ref.id, { epoch: event.ref.epoch, slot: event.slot, spec: event.spec, permanent: false });
    }

    // 峰值按本事件释放前同时在场的容量核算（与规划器/运行时的释放前峰值一致）。
    peakSlotBytes = Math.max(peakSlotBytes, activeSlotBytes);
    logicalPeakBytes = Math.max(logicalPeakBytes, currentBytes + eventScratch);

    const releases: ValueRef[] = [];
    if (event.kind === "compute") {
      const releaseKeys = new Set(event.release.map(refKey));
      demand(releaseKeys.size === event.release.length, "PLAN",
        `${refKey(event.ref)} 的释放列表含重复项`);
      for (const ref of event.release) {
        const entry = live.get(ref.id);
        demand(entry && entry.epoch === ref.epoch && !entry.permanent && !outputValues.has(ref.id),
          "PLAN", `${refKey(event.ref)} 释放了常驻、钉住或不在场的值 ${refKey(ref)}`);
        currentBytes -= size(entry.spec);
        activeSlotBytes -= byteWidth(slots.get(entry.slot)!.dtype) * slots.get(entry.slot)!.elements;
        slotOwners.delete(entry.slot);
        live.delete(ref.id);
        releases.push({ ...ref });
      }
      demand(event.scratchBytes >= 0 && event.visits >= 1, "PLAN",
        `${refKey(event.ref)} 的工作量记录无效`);
    }
    trace.push({
      kind: event.kind, id: event.ref.id, epoch: event.ref.epoch, slot: event.slot,
      kernel: event.kind === "compute" ? event.call.kind : null,
      recompute: event.kind === "compute" ? event.recompute : false,
      occupancy: currentBytes, workspace: eventScratch,
      visits: event.visits, reused, reads, releases,
      remainingValues: [...live.keys()].sort(),
    });
  }

  // 终态：所有活跃节点都有首次计算，留下的恰是对外输出与常驻源。
  for (const entry of bound.nodes) {
    if (active.has(entry.node.id)) {
      demand(primarySeen.has(entry.node.id), "PLAN", `图值 ${entry.node.id} 缺少首次计算`);
    }
  }
  const expectedLive = new Set([...outputValues, ...permanent]);
  demand(live.size === expectedLive.size && [...expectedLive].every(id => live.has(id)),
    "PLAN", "扩展计划退出时保留的值与对外合同不符");
  for (const id of outputValues) {
    demand(live.get(id)?.epoch === 0, "PLAN", `对外输出 ${id} 交付的不是首次计算值`);
  }
  const requiredBytes = sourceBytes + arenaBytes + workspaceBytes;
  demand(requiredBytes <= plan.config.budgetBytes && requiredBytes === plan.requiredBytes
    && sourceBytes === plan.sourceBytes && arenaBytes === plan.slotBytes
    && workspaceBytes === plan.scratchBytes && logicalPeakBytes === plan.logicalPeakBytes
    && estimatedVisits === plan.estimatedVisits && recomputeVisits === (plan.recomputeVisits ?? 0)
    && reloadVisits === (plan.reloadVisits ?? 0) && peakSlotBytes === (plan.peakSlotBytes ?? arenaBytes),
    "PLAN", "扩展计划追踪的容量或访问量与摘要不符");
  demand(estimatedVisits <= (plan.config.visitBudget ?? Number.MAX_SAFE_INTEGER),
    "PLAN", "扩展计划超出登记的元素访问额度");
  return {
    sourceBytes, arenaBytes, workspaceBytes, requiredBytes, logicalPeakBytes,
    retainedBytes: currentBytes, estimatedVisits, reusedWrites,
    recomputeVisits, reloadVisits, peakSlotBytes, eventSteps: trace,
  };
}

function verifyEventStats(trace: EventPlanTrace, stats: RuntimeStats): void {
  demand(Array.isArray(stats.events) && stats.events.length === trace.eventSteps.length,
    "CORRUPT", "运行事件数与计划不符");
  demand(stats.requiredBytes === trace.requiredBytes && stats.sourceBytes === trace.sourceBytes
    && stats.slotBytes === trace.arenaBytes && stats.scratchBytes === trace.workspaceBytes
    && stats.logicalPeakBytes === trace.logicalPeakBytes && stats.retainedBytes === trace.retainedBytes
    && stats.visits === trace.estimatedVisits && stats.reusedWrites === trace.reusedWrites
    && stats.recomputeVisits === trace.recomputeVisits && stats.reloadVisits === trace.reloadVisits
    && stats.peakSlotBytes === trace.peakSlotBytes,
    "CORRUPT", "保存的扩展运行总量与计划的容量或访问证据不符");
  demand(Number.isFinite(stats.durationMs) && stats.durationMs >= 0, "CORRUPT", "运行计时无效");
  const counts: RuntimeStats["kernels"] = {};
  for (const [i, planned] of trace.eventSteps.entries()) {
    const ran = stats.events![i];
    demand(ran.kind === planned.kind && ran.id === planned.id && ran.epoch === planned.epoch
      && ran.slot === planned.slot && ran.recompute === planned.recompute
      && ran.occupiedBytes === planned.occupancy && ran.scratchBytes === planned.workspace
      && ran.visits === planned.visits && ran.reused === planned.reused
      && Number.isFinite(ran.durationMs) && ran.durationMs >= 0 && ran.durationMs <= stats.durationMs,
    "CORRUPT", `事件 ${planned.id}#${planned.epoch} 的运行证据与计划不符`);
    if (ran.kernel !== null) {
      counts[ran.kernel] = (counts[ran.kernel] ?? 0) + 1;
    }
  }
  demand(digest(counts) === digest(stats.kernels), "CORRUPT", "运行内核计数与事件记录不符");
}

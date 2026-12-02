import { performance } from "node:perf_hooks";
import { BoundGraph } from "../graph/bind.js";
import { count, materialize, serialize, storage, Tensor, TensorLiteral } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { applyKernel } from "../cpu/kernels.js";
import { Kernel } from "../cpu/contract.js";
import { Plan, PlanEvent } from "./plan.js";

export interface StepStats {
  id: string;
  kernel: Kernel;
  slot: number;
  occupiedBytes: number;
  scratchBytes: number;
  visits: number;
  reused: boolean;
  durationMs: number;
}

export interface EventStats {
  kind: "load" | "compute";
  id: string;
  epoch: number;
  slot: number;
  kernel: Kernel | null;
  recompute: boolean;
  occupiedBytes: number;
  scratchBytes: number;
  visits: number;
  reused: boolean;
  durationMs: number;
}

export interface RuntimeStats {
  requiredBytes: number;
  sourceBytes: number;
  slotBytes: number;
  scratchBytes: number;
  logicalPeakBytes: number;
  retainedBytes: number;
  reusedWrites: number;
  visits: number;
  kernels: Partial<Record<Kernel, number>>;
  durationMs: number;
  steps: StepStats[];
  events?: EventStats[];
  recomputeVisits?: number;
  reloadVisits?: number;
  peakSlotBytes?: number;
}

export interface Execution {
  outputs: Record<string, TensorLiteral>;
  stats: RuntimeStats;
}

export function runPlan(bound: BoundGraph, plan: Plan): Execution {
  if (plan.events !== undefined) {
    return runPlanWithEvents(bound, plan);
  }
  const started = performance.now();
  const values = new Map<string, Tensor>();
  for (const id of plan.sources) {
    values.set(id, materialize(bound.sources.get(id)!));
  }
  const arena = plan.slots.map(slot => storage(slot.dtype, slot.elements));
  const sourceBytes = [...values.values()].reduce((total, tensor) => total + tensor.data.byteLength, 0);
  const slotBytes = arena.reduce((total, slot) => total + slot.byteLength, 0);
  const scratch = new ArrayBuffer(plan.scratchBytes);
  const scratchBytes = scratch.byteLength;
  const requiredBytes = sourceBytes + slotBytes + scratchBytes;
  demand(requiredBytes === plan.requiredBytes && requiredBytes <= plan.config.budgetBytes,
    "PLAN", "实际张量容量与获准预算不一致");
  const nodes = new Map(bound.nodes.map(node => [node.node.id, node]));
  const owners = new Map<number, string>();
  const slotsByValue = new Map<string, number>();
  const written = new Set<number>();
  const kernels: RuntimeStats["kernels"] = {};
  const steps: StepStats[] = [];
  let reusedWrites = 0;
  let visits = 0;
  let live = sourceBytes;
  let logicalPeakBytes = live;

  for (const step of plan.steps) {
    const target = arena[step.slot];
    const node = nodes.get(step.id);
    demand(node && target && !owners.has(step.slot), "PLAN", `步骤 ${step.id} 的槽被占用或不存在`);
    const operands = step.args.map(id => {
      const value = values.get(id);
      demand(value, "PLAN", `步骤 ${step.id} 读到了已释放的值 ${id}`);
      return value.data;
    });
    const data = target.subarray(0, count(step.spec.shape));
    demand(data.length === count(step.spec.shape), "PLAN", `${step.id} 的槽容量不足`);
    const start = performance.now();
    const actualVisits = applyKernel(node, step.call, operands, data, scratch);
    const durationMs = performance.now() - start;
    demand(actualVisits === step.visits, "PLAN", `${step.id} 的内核访问次数超出计划`);
    values.set(step.id, { ...step.spec, data });
    owners.set(step.slot, step.id);
    slotsByValue.set(step.id, step.slot);
    const reused = written.has(step.slot);
    if (reused) reusedWrites++;
    written.add(step.slot);
    const kernel = step.call.kind;
    kernels[kernel] = (kernels[kernel] ?? 0) + 1;
    visits += actualVisits;
    live += data.byteLength;
    logicalPeakBytes = Math.max(logicalPeakBytes, live + step.scratchBytes);
    steps.push({
      id: step.id, kernel, slot: step.slot, occupiedBytes: live,
      scratchBytes: step.scratchBytes, visits: actualVisits, reused, durationMs,
    });
    for (const expired of step.release) {
      const value = values.get(expired);
      demand(value, "PLAN", `释放了不存在的图值 ${expired}`);
      live -= value.data.byteLength;
      values.delete(expired);
      const slot = slotsByValue.get(expired);
      if (slot !== undefined) {
        owners.delete(slot);
        slotsByValue.delete(expired);
      }
    }
  }
  demand(logicalPeakBytes === plan.logicalPeakBytes && visits === plan.estimatedVisits,
    "PLAN", "运行统计与计划的生存期或工作量不一致");
  const outputs = Object.fromEntries(Object.entries(plan.outputs).map(([name, id]) => {
    const tensor = values.get(id);
    demand(tensor, "PLAN", `输出 ${name} 的值未保留`);
    return [name, serialize(tensor)];
  }));
  return {
    outputs,
    stats: {
      requiredBytes, sourceBytes, slotBytes, scratchBytes, logicalPeakBytes, retainedBytes: live,
      reusedWrites, visits, kernels, steps, durationMs: performance.now() - started,
    },
  };
}

interface LiveValue {
  tensor: Tensor;
  epoch: number;
  slot: number;
  permanent: boolean;
}

function runPlanWithEvents(bound: BoundGraph, plan: Plan): Execution {
  const started = performance.now();
  demand(plan.steps.length === 0, "PLAN", "扩展计划不应携带经典步骤");
  const events: PlanEvent[] = plan.events!;
  const permanent = new Set(plan.permanentSources ?? []);
  const streamed = new Set(plan.streamedSources ?? []);
  demand(permanent.size + streamed.size === plan.sources.length
    && plan.sources.every(id => permanent.has(id) || streamed.has(id)),
    "PLAN", "扩展计划的输入驻留分类不完整");

  const values = new Map<string, LiveValue>();
  let sourceBytes = 0;
  for (const id of permanent) {
    const tensor = materialize(bound.sources.get(id)!);
    sourceBytes += tensor.data.byteLength;
    values.set(id, { tensor, epoch: 0, slot: -1, permanent: true });
  }
  const arena = plan.slots.map(slot => storage(slot.dtype, slot.elements));
  const slotOwners = new Map<number, string>();
  const written = new Set<number>();
  const scratch = new ArrayBuffer(plan.scratchBytes);
  const slotBytes = arena.reduce((total, slot) => total + slot.byteLength, 0);
  const scratchBytes = scratch.byteLength;
  const requiredBytes = sourceBytes + slotBytes + scratchBytes;
  demand(requiredBytes === plan.requiredBytes && requiredBytes <= plan.config.budgetBytes,
    "PLAN", "实际张量容量与获准预算不一致");

  const nodes = new Map(bound.nodes.map(node => [node.node.id, node]));
  const kernels: RuntimeStats["kernels"] = {};
  const eventStats: EventStats[] = [];
  let reusedWrites = 0;
  let visits = 0;
  let recomputeVisits = 0;
  let reloadVisits = 0;
  let liveBytes = sourceBytes;
  let activeSlotBytes = 0;
  let peakSlotBytes = 0;
  let logicalPeakBytes = liveBytes;

  function slotCapacity(slotId: number): number {
    return arena[slotId].byteLength;
  }

  function resolve(ref: { id: string; epoch: number }, consumer: string): Tensor {
    const entry = values.get(ref.id);
    demand(entry && entry.epoch === ref.epoch, "PLAN",
      `步骤 ${consumer} 读到的 ${ref.id}#${ref.epoch} 不在场（实际为 ${entry ? `#${entry.epoch}` : "已释放"}）`);
    return entry.tensor;
  }

  for (const event of events) {
    const target = arena[event.slot];
    demand(target && !slotOwners.has(event.slot), "PLAN",
      `事件 ${event.ref.id}#${event.ref.epoch} 的槽被占用或不存在`);
    const reused = written.has(event.slot);
    if (reused) reusedWrites++;
    written.add(event.slot);
    const start = performance.now();
    if (event.kind === "load") {
      const source = bound.sources.get(event.ref.id);
      demand(source && streamed.has(event.ref.id),
        "PLAN", `装入事件 ${event.ref.id}#${event.ref.epoch} 未获准流式`);
      demand(source.dtype === event.spec.dtype
        && source.shape.length === event.spec.shape.length
        && source.shape.every((dim, i) => dim === event.spec.shape[i]),
        "PLAN", `重装输入 ${event.ref.id} 的合同与原图不符`);
      const data = target.subarray(0, source.data.length);
      data.set(source.data);
      const actualVisits = source.data.length;
      demand(actualVisits === event.visits, "PLAN", `${event.ref.id} 的重装访问次数超出计划`);
      visits += actualVisits;
      reloadVisits += actualVisits;
      liveBytes += data.byteLength;
      activeSlotBytes += slotCapacity(event.slot);
      peakSlotBytes = Math.max(peakSlotBytes, activeSlotBytes);
      logicalPeakBytes = Math.max(logicalPeakBytes, liveBytes);
      slotOwners.set(event.slot, event.ref.id);
      values.set(event.ref.id, {
        tensor: { ...event.spec, data }, epoch: event.ref.epoch, slot: event.slot, permanent: false,
      });
      eventStats.push({
        kind: "load", id: event.ref.id, epoch: event.ref.epoch, slot: event.slot, kernel: null,
        recompute: false, occupiedBytes: liveBytes, scratchBytes: 0, visits: actualVisits,
        reused, durationMs: performance.now() - start,
      });
      continue;
    }
    const node = nodes.get(event.ref.id);
    demand(node && event.spec.dtype === node.output.dtype
      && event.spec.shape.length === node.output.shape.length
      && event.spec.shape.every((dim, i) => dim === node.output.shape[i]),
      "PLAN", `计算事件 ${event.ref.id} 的张量合同与原图不符`);
    const operands = event.args.map(ref => resolve(ref, event.ref.id).data);
    const data = target.subarray(0, count(event.spec.shape));
    demand(data.length === count(event.spec.shape), "PLAN", `${event.ref.id} 的槽容量不足`);
    const actualVisits = applyKernel(node, event.call, operands, data, scratch);
    demand(actualVisits === event.visits, "PLAN", `${event.ref.id} 的内核访问次数超出计划`);
    const kernel = event.call.kind;
    kernels[kernel] = (kernels[kernel] ?? 0) + 1;
    visits += actualVisits;
    if (event.recompute) recomputeVisits += actualVisits;
    liveBytes += data.byteLength;
    activeSlotBytes += slotCapacity(event.slot);
    peakSlotBytes = Math.max(peakSlotBytes, activeSlotBytes);
    logicalPeakBytes = Math.max(logicalPeakBytes, liveBytes + event.scratchBytes);
    slotOwners.set(event.slot, event.ref.id);
    values.set(event.ref.id, {
      tensor: { ...event.spec, data }, epoch: event.ref.epoch, slot: event.slot, permanent: false,
    });
    for (const ref of event.release) {
      const entry = values.get(ref.id);
      demand(entry && entry.epoch === ref.epoch && !entry.permanent,
        "PLAN", `事件释放了不在场或常驻的值 ${ref.id}#${ref.epoch}`);
      liveBytes -= entry.tensor.data.byteLength;
      activeSlotBytes -= slotCapacity(entry.slot);
      slotOwners.delete(entry.slot);
      values.delete(ref.id);
    }
    eventStats.push({
      kind: "compute", id: event.ref.id, epoch: event.ref.epoch, slot: event.slot, kernel,
      recompute: event.recompute, occupiedBytes: liveBytes, scratchBytes: event.scratchBytes,
      visits: actualVisits, reused, durationMs: performance.now() - start,
    });
  }

  demand(visits === plan.estimatedVisits
    && recomputeVisits === (plan.recomputeVisits ?? 0)
    && reloadVisits === (plan.reloadVisits ?? 0)
    && logicalPeakBytes === plan.logicalPeakBytes
    && peakSlotBytes === (plan.peakSlotBytes ?? slotBytes)
    && slotBytes === plan.slotBytes && sourceBytes === plan.sourceBytes
    && scratchBytes === plan.scratchBytes,
    "PLAN", "运行统计与计划的生存期或工作量不一致");
  const outputs = Object.fromEntries(Object.entries(plan.outputs).map(([name, id]) => {
    const entry = values.get(id);
    demand(entry && entry.epoch === 0, "PLAN", `输出 ${name} 未保留为原图的首次计算值`);
    return [name, serialize(entry.tensor)];
  }));
  return {
    outputs,
    stats: {
      requiredBytes, sourceBytes, slotBytes, scratchBytes, logicalPeakBytes, retainedBytes: liveBytes,
      reusedWrites, visits, kernels, steps: [], durationMs: performance.now() - started,
      events: eventStats, recomputeVisits, reloadVisits, peakSlotBytes,
    },
  };
}

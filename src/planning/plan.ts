import { BoundGraph, BoundNode } from "../graph/bind.js";
import { byteWidth, count, DType, TensorSpec } from "../graph/tensor.js";
import { demand, fields, integer, option, WorkbenchError } from "../graph/wire.js";
import { kernelCost, KernelCall, prepareKernel, KernelPolicy } from "../cpu/contract.js";
import { digest } from "../ledger/digest.js";

export const ENGINE = "cpu-v1";
export const MAX_BYTES = 256 * 2 ** 20;
export const MAX_VISITS = 50_000_000;
export const MAX_EXPORTED_ELEMENTS = 2 ** 20;
export const MAX_EVENTS = 1024;
export type BufferPolicy = "auto" | "fresh" | "reuse";
export type Capability = "off" | "allow";

export interface Configuration {
  budgetBytes: number;
  buffers: BufferPolicy;
  kernels: KernelPolicy;
  recompute?: Capability;
  streaming?: Capability;
  visitBudget?: number;
}

export interface ValueRef {
  id: string;
  epoch: number;
}

export interface LoadEvent {
  kind: "load";
  ref: ValueRef;
  slot: number;
  spec: TensorSpec;
  bytes: number;
  visits: number;
}

export interface ComputeEvent {
  kind: "compute";
  ref: ValueRef;
  slot: number;
  call: KernelCall;
  spec: TensorSpec;
  args: ValueRef[];
  release: ValueRef[];
  scratchBytes: number;
  visits: number;
  recompute: boolean;
}

export type PlanEvent = LoadEvent | ComputeEvent;

export interface Slot {
  id: number;
  dtype: DType;
  elements: number;
}

export interface Step {
  id: string;
  call: KernelCall;
  scratchBytes: number;
  slot: number;
  spec: TensorSpec;
  args: string[];
  release: string[];
  visits: number;
}

export interface Plan {
  id: string;
  engine: typeof ENGINE;
  graphHash: string;
  inputSpecs: Record<string, TensorSpec>;
  outputs: Record<string, string>;
  config: Configuration;
  strategy: Exclude<BufferPolicy, "auto">;
  sources: string[];
  steps: Step[];
  slots: Slot[];
  pruned: string[];
  sourceBytes: number;
  scratchBytes: number;
  slotBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  estimatedVisits: number;
  outputElements: number;
  // 仅在开启重算或流式装入能力的计划中出现。
  events?: PlanEvent[];
  permanentSources?: string[];
  streamedSources?: string[];
  recomputeVisits?: number;
  reloadVisits?: number;
  peakSlotBytes?: number;
}

export function capabilityEnabled(config: Configuration): boolean {
  return config.recompute === "allow" || config.streaming === "allow";
}

export function readConfiguration(value: unknown): Configuration {
  const raw = fields(value, "config", [], ["budgetBytes", "buffers", "kernels", "recompute", "streaming", "visitBudget"]);
  const recompute = option(raw.recompute ?? "off", "recompute", ["off", "allow"]);
  const streaming = option(raw.streaming ?? "off", "streaming", ["off", "allow"]);
  const enabled = recompute === "allow" || streaming === "allow";
  const visitBudget = raw.visitBudget === undefined
    ? (enabled ? MAX_VISITS : undefined)
    : integer(raw.visitBudget, "visitBudget", 1, MAX_VISITS);
  if (visitBudget !== undefined) {
    demand(enabled, "FORMAT", "visitBudget 只在开启重算或流式装入的计划中有效");
  }
  return {
    budgetBytes: integer(raw.budgetBytes ?? 32 * 2 ** 20, "budgetBytes", 0, MAX_BYTES),
    buffers: option(raw.buffers ?? "auto", "buffers", ["auto", "fresh", "reuse"]),
    kernels: option(raw.kernels ?? "auto", "kernels", ["auto", "scalar", "tiled", "packed"]),
    ...(recompute === "allow" ? { recompute: "allow" as const } : {}),
    ...(streaming === "allow" ? { streaming: "allow" as const } : {}),
    ...(visitBudget !== undefined ? { visitBudget } : {}),
  };
}

/** 写入计划摘要与参与指纹的配置；关闭的能力保持键缺省，旧计划摘要逐字不变。 */
export function planConfiguration(config: Configuration): Configuration {
  if (!capabilityEnabled(config)) {
    return { budgetBytes: config.budgetBytes, buffers: config.buffers, kernels: config.kernels };
  }
  return {
    budgetBytes: config.budgetBytes,
    buffers: config.buffers,
    kernels: config.kernels,
    recompute: config.recompute === "allow" ? "allow" : "off",
    streaming: config.streaming === "allow" ? "allow" : "off",
    visitBudget: config.visitBudget ?? MAX_VISITS,
  };
}

export function activeValues(bound: BoundGraph): Set<string> {
  const active = new Set(Object.values(bound.graph.outputs));
  for (let i = bound.nodes.length - 1; i >= 0; i--) {
    const { node } = bound.nodes[i];
    if (active.has(node.id)) {
      for (const arg of node.args) active.add(arg);
    }
  }
  return active;
}

function bytes(spec: TensorSpec): number {
  return byteWidth(spec.dtype) * count(spec.shape);
}

function inputSpecs(bound: BoundGraph): Record<string, TensorSpec> {
  return Object.fromEntries(Object.keys(bound.graph.inputs).sort().map(id => {
    const { dtype, shape } = bound.sources.get(id)!;
    return [id, { dtype, shape }];
  }));
}

interface Schedule {
  sources: string[];
  pruned: string[];
  sourceBytes: number;
  scratchBytes: number;
  steps: Omit<Step, "slot">[];
  estimatedVisits: number;
  logicalPeakBytes: number;
  outputElements: number;
}

function schedule(bound: BoundGraph, policy: KernelPolicy): Schedule {
  const outputElements = Object.values(bound.graph.outputs).reduce((sum, id) => sum + count(bound.specs.get(id)!.shape), 0);
  demand(outputElements <= MAX_EXPORTED_ELEMENTS, "OUTPUT_LIMIT",
    `命名输出合计 ${outputElements} 个元素，超过可回传上限 ${MAX_EXPORTED_ELEMENTS}`);
  const active = activeValues(bound);
  const nodes = bound.nodes.filter(({ node }) => active.has(node.id));
  const sources = [...bound.sources.keys()].filter(id => active.has(id)).sort();
  const sourceBytes = sources.reduce((total, id) => total + bytes(bound.specs.get(id)!), 0);
  const lastUse = new Map<string, number>();
  for (const [index, { node }] of nodes.entries()) {
    for (const arg of node.args) {
      lastUse.set(arg, index);
    }
  }
  for (const id of Object.values(bound.graph.outputs)) {
    lastUse.set(id, nodes.length);
  }
  let live = sourceBytes;
  let logicalPeakBytes = live;
  let estimatedVisits = 0;
  let scratchBytes = 0;
  const steps = nodes.map((boundNode: BoundNode, index) => {
    const { node, output } = boundNode;
    live += bytes(output);
    const call = prepareKernel(boundNode, policy);
    const cost = kernelCost(boundNode, call);
    logicalPeakBytes = Math.max(logicalPeakBytes, live + cost.scratchBytes);
    scratchBytes = Math.max(scratchBytes, cost.scratchBytes);
    const release = [...new Set(node.args)].filter(arg => lastUse.get(arg) === index);
    for (const id of release) {
      live -= bytes(bound.specs.get(id)!);
    }
    estimatedVisits += cost.visits;
    return {
      id: node.id, call, spec: output, args: node.args, release, ...cost,
    };
  });
  const pruned = bound.nodes.filter(({ node }) => !active.has(node.id)).map(({ node }) => node.id);
  return { sources, pruned, sourceBytes, scratchBytes, steps, estimatedVisits, logicalPeakBytes, outputElements };
}

function assign(schedule: Schedule, strategy: Plan["strategy"]): Pick<Plan, "steps" | "slots" | "slotBytes" | "requiredBytes"> {
  const slots: Slot[] = [];
  const owner = new Map<string, Slot>();
  const free = new Set<Slot>();
  const steps = schedule.steps.map(step => {
    const elements = count(step.spec.shape);
    let slot: Slot | undefined;
    if (strategy === "reuse") {
      for (const available of free) {
        if (available.dtype === step.spec.dtype && available.elements >= elements
          && (slot === undefined || available.elements < slot.elements
            || available.elements === slot.elements && available.id < slot.id)) {
          slot = available;
        }
      }
    }
    if (slot === undefined) {
      slot = { id: slots.length, dtype: step.spec.dtype, elements };
      slots.push(slot);
    } else {
      free.delete(slot);
    }
    owner.set(step.id, slot);
    for (const id of step.release) {
      const released = owner.get(id);
      if (released) {
        owner.delete(id);
        free.add(released);
      }
    }
    return { ...step, slot: slot.id };
  });
  const slotBytes = slots.reduce((total, slot) => total + slot.elements * byteWidth(slot.dtype), 0);
  return { steps, slots, slotBytes, requiredBytes: schedule.sourceBytes + slotBytes + schedule.scratchBytes };
}

export function planGraph(bound: BoundGraph, config: Configuration): Plan {
  if (capabilityEnabled(config)) {
    return planGraphWithEvents(bound, config);
  }
  function choose(prepared: Schedule) {
    const preferred: Plan["strategy"] = config.buffers === "reuse" ? "reuse" : "fresh";
    const arena = assign(prepared, preferred);
    if (config.buffers === "auto" && arena.requiredBytes > config.budgetBytes) {
      return { strategy: "reuse" as const, ...assign(prepared, "reuse") };
    }
    return { strategy: preferred, ...arena };
  }

  let prepared = schedule(bound, config.kernels);
  let selected = choose(prepared);
  if (config.kernels === "auto" && prepared.scratchBytes > 0
    && (selected.requiredBytes > config.budgetBytes || prepared.estimatedVisits > MAX_VISITS)) {
    prepared = schedule(bound, "scalar");
    selected = choose(prepared);
  }
  demand(prepared.estimatedVisits <= MAX_VISITS, "WORK_LIMIT",
    `图预计访问 ${prepared.estimatedVisits} 次，超过 ${MAX_VISITS}`);
  if (selected.requiredBytes > config.budgetBytes) {
    throw new WorkbenchError("BUDGET", `需要 ${selected.requiredBytes} 字节，预算为 ${config.budgetBytes}`, {
      budgetBytes: config.budgetBytes, requiredBytes: selected.requiredBytes,
      logicalPeakBytes: prepared.logicalPeakBytes, strategy: selected.strategy,
    });
  }
  const planBody: Omit<Plan, "id"> = {
    engine: ENGINE,
    graphHash: digest(bound.graph),
    inputSpecs: inputSpecs(bound),
    outputs: bound.graph.outputs,
    config: planConfiguration(config),
    ...prepared,
    ...selected,
  };
  return { id: digest(planBody), ...planBody };
}

interface Decisions {
  stream: Set<string>;
  drop: Set<string>;
}

interface Candidate {
  events: PlanEvent[];
  slots: Slot[];
  slotBytes: number;
  peakSlotBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  scratchBytes: number;
  estimatedVisits: number;
  recomputeVisits: number;
  reloadVisits: number;
  sourceBytes: number;
  permanentSources: string[];
  streamedSources: string[];
  key: string;
}

const SEARCH_LEAF_LIMIT = 40_000;

function planGraphWithEvents(bound: BoundGraph, config: Configuration): Plan {
  const visitBudget = config.visitBudget ?? MAX_VISITS;
  const allowRecompute = config.recompute === "allow";
  const allowStreaming = config.streaming === "allow";
  const active = activeValues(bound);
  const nodes = bound.nodes.filter(({ node }) => active.has(node.id));
  const outputValues = new Set(Object.values(bound.graph.outputs));
  const sourceSpecs = new Map([...bound.sources.entries()].filter(([id]) => active.has(id)));
  const constantNames = new Set(Object.keys(bound.graph.constants));
  const inputNames = Object.keys(bound.graph.inputs).filter(id => active.has(id)).sort();
  const outputElements = Object.values(bound.graph.outputs)
    .reduce((sum, id) => sum + count(bound.specs.get(id)!.shape), 0);
  demand(outputElements <= MAX_EXPORTED_ELEMENTS, "OUTPUT_LIMIT",
    `命名输出合计 ${outputElements} 个元素，超过可回传上限 ${MAX_EXPORTED_ELEMENTS}`);

  // 每个值在哪些拓扑位置被读取（0..nodes.length），位置 nodes.length 表示最终输出保留。
  const consumers = new Map<string, number[]>();
  for (const [index, { node }] of nodes.entries()) {
    for (const arg of new Set(node.args)) {
      if (active.has(arg)) {
        (consumers.get(arg) ?? consumers.set(arg, []).get(arg)!).push(index);
      }
    }
  }
  for (const id of outputValues) {
    (consumers.get(id) ?? consumers.set(id, []).get(id)!).push(nodes.length);
  }

  // 可流式的源：图登记输入（常量不能从输入登记重装）、未被对外输出钉住。
  const streamable = new Set(inputNames.filter(id => !outputValues.has(id)));
  // 可在两次使用之间释放的内部值：非输出、有多个消费点。
  const droppable = nodes
    .map(({ node }) => node.id)
    .filter(id => !outputValues.has(id) && (consumers.get(id)?.length ?? 0) > 1);

  // 决策顺序固定，保证搜索与指纹确定。
  const streamDecisions = allowStreaming ? [...streamable] : [];
  const dropDecisions = allowRecompute ? droppable : [];
  // 决策空间为 2^n；限制 n 使枚举始终完备，绝不静默截断后给出次优或误判的计划。
  const MAX_DECISIONS = 15;
  demand(streamDecisions.length + dropDecisions.length <= MAX_DECISIONS, "WORK_LIMIT",
    `可重算/可流式的决策点有 ${streamDecisions.length + dropDecisions.length} 个，超过完备搜索上限 ${MAX_DECISIONS}`);

  function callFor(boundNode: BoundNode, kernelPolicy: KernelPolicy): KernelCall {
    return prepareKernel(boundNode, kernelPolicy);
  }

  function build(kernelPolicy: KernelPolicy, decisions: Decisions): Candidate {
    const events: PlanEvent[] = [];
    const live = new Map<string, { epoch: number; slot: number; spec: TensorSpec; permanent: boolean }>();
    const free: Slot[] = [];
    const slots: Slot[] = [];
    const nextEpoch = new Map<string, number>();
    let peakSlotBytes = 0;
    let activeSlotBytes = 0;
    let logicalPeakBytes = 0;
    let scratchBytes = 0;
    let estimatedVisits = 0;
    let recomputeVisits = 0;
    let reloadVisits = 0;
    let liveBytes = 0;

    function slotFootprint(slot: Slot): number {
      return slot.elements * byteWidth(slot.dtype);
    }

    // 逻辑峰值按“释放前同时驻留的张量 + 该事件内核暂存”逐时刻核算，
    // 不能把全局最大驻留与全局最大暂存直接相加（二者可能不在同一时刻）。
    function recordPeak(eventScratch: number): void {
      peakSlotBytes = Math.max(peakSlotBytes, activeSlotBytes);
      logicalPeakBytes = Math.max(logicalPeakBytes, liveBytes + eventScratch);
    }

    function acquire(spec: TensorSpec): { slot: Slot } {
      const elements = count(spec.shape);
      let chosen: Slot | undefined;
      for (const available of free) {
        if (available.dtype === spec.dtype && available.elements >= elements
          && (chosen === undefined || available.elements < chosen.elements
            || available.elements === chosen.elements && available.id < chosen.id)) {
          chosen = available;
        }
      }
      if (chosen === undefined) {
        chosen = { id: slots.length, dtype: spec.dtype, elements };
        slots.push(chosen);
      } else {
        free.splice(free.indexOf(chosen), 1);
      }
      activeSlotBytes += slotFootprint(chosen);
      return { slot: chosen };
    }

    function releaseRef(ref: ValueRef): boolean {
      const current = live.get(ref.id);
      if (!current || current.epoch !== ref.epoch) return false;
      const slot = slots[current.slot];
      live.delete(ref.id);
      free.push(slot);
      activeSlotBytes -= slotFootprint(slot);
      liveBytes -= byteWidth(slot.dtype) * count(current.spec.shape);
      return true;
    }

    function ensure(id: string): ValueRef {
      const present = live.get(id);
      if (present) return { id, epoch: present.epoch };
      const spec = bound.specs.get(id)!;
      if (sourceSpecs.has(id)) {
        demand(decisions.stream.has(id), "PLAN", `${id} 需要重新装入，但该输入未获准流式`);
        const elements = count(spec.shape);
        const { slot } = acquire(spec);
        const visits = elements;
        reloadVisits += visits;
        estimatedVisits += visits;
        const epoch = nextEpoch.get(id) ?? 0;
        nextEpoch.set(id, epoch + 1);
        const eventSpec: TensorSpec = { dtype: spec.dtype, shape: [...spec.shape] };
        live.set(id, { epoch, slot: slot.id, spec: eventSpec, permanent: false });
        liveBytes += elements * byteWidth(spec.dtype);
        const ref = { id, epoch };
        events.push({
          kind: "load", ref, slot: slot.id, spec: eventSpec,
          bytes: elements * byteWidth(spec.dtype), visits,
        });
        recordPeak(0);
        return ref;
      }
      // 重算闭包：收集所有当前不在场的祖先内部值，按拓扑序重算。
      const closure: string[] = [];
      const queued = new Set<string>();
      function collect(target: string): void {
        const boundNode = bound.nodes.find(entry => entry.node.id === target)!;
        for (const arg of boundNode.node.args) {
          if (!active.has(arg) || live.has(arg) || queued.has(arg)) continue;
          if (sourceSpecs.has(arg)) {
            ensure(arg);
            continue;
          }
          queued.add(arg);
          collect(arg);
          closure.push(arg);
        }
      }
      collect(id);
      closure.push(id);
      demand(closure.every(target => !outputValues.has(target)),
        "PLAN", `对外输出值 ${id} 不允许通过重算恢复`);
      const computed: ValueRef[] = [];
      // 闭包中除最终目标外的祖先都是为本次重算临时拉起的，目标物化后立即让出。
      const temporaryAncestors = new Set(closure.slice(0, -1));
      for (const target of closure) {
        const boundNode = bound.nodes.find(entry => entry.node.id === target)!;
        const argRefs = boundNode.node.args
          .filter(arg => active.has(arg))
          .map(arg => ensure(arg));
        const call = callFor(boundNode, kernelPolicy);
        const cost = kernelCost(boundNode, call);
        const { slot } = acquire(boundNode.output);
        const epoch = nextEpoch.get(target) ?? 0;
        nextEpoch.set(target, epoch + 1);
        live.set(target, { epoch, slot: slot.id, spec: boundNode.output, permanent: false });
        liveBytes += byteWidth(boundNode.output.dtype) * count(boundNode.output.shape);
        const ref = { id: target, epoch };
        estimatedVisits += cost.visits;
        recomputeVisits += cost.visits;
        scratchBytes = Math.max(scratchBytes, cost.scratchBytes);
        const release: ValueRef[] = [];
        const event: ComputeEvent = {
          kind: "compute", ref, slot: slot.id, call, spec: boundNode.output, args: argRefs,
          release, scratchBytes: cost.scratchBytes, visits: cost.visits, recompute: true,
        };
        events.push(event);
        computed.push(ref);
        recordPeak(cost.scratchBytes);
        // 临时祖先在其（重算的）消费者已取得引用后即可释放，缩小重算工作集。
        if (temporaryAncestors.has(target)) {
          if (releaseRef(ref)) release.push(ref);
          recordPeak(cost.scratchBytes);
        }
      }
      return computed[computed.length - 1];
    }

    // 常驻源：常量与未选择流式的输入，全程驻留，不占事件槽。
    const permanentSources = [...sourceSpecs.keys()]
      .filter(id => constantNames.has(id) || !decisions.stream.has(id)).sort();
    const streamedSources = [...sourceSpecs.keys()].filter(id => decisions.stream.has(id)).sort();
    const sourceBytes = permanentSources.reduce((total, id) => total + bytes(bound.specs.get(id)!), 0);
    for (const id of permanentSources) {
      live.set(id, { epoch: 0, slot: -1, spec: bound.specs.get(id)!, permanent: true });
    }
    liveBytes = sourceBytes;
    recordPeak(0);

    for (const [index, boundNode] of nodes.entries()) {
      const argRefs = boundNode.node.args
        .filter(arg => active.has(arg))
        .map(arg => ensure(arg));
      const call = callFor(boundNode, kernelPolicy);
      const cost = kernelCost(boundNode, call);
      const { slot } = acquire(boundNode.output);
      const id = boundNode.node.id;
      nextEpoch.set(id, 1);
      live.set(id, { epoch: 0, slot: slot.id, spec: boundNode.output, permanent: false });
      liveBytes += byteWidth(boundNode.output.dtype) * count(boundNode.output.shape);
      estimatedVisits += cost.visits;
      scratchBytes = Math.max(scratchBytes, cost.scratchBytes);
      recordPeak(cost.scratchBytes);
      const release: ValueRef[] = [];
      const event: ComputeEvent = {
        kind: "compute", ref: { id, epoch: 0 }, slot: slot.id, call,
        spec: boundNode.output, args: argRefs, release, scratchBytes: cost.scratchBytes,
        visits: cost.visits, recompute: false,
      };
      events.push(event);
      // 本步之后的统一清扫：覆盖本步参数以及为本次计算临时重算的整条祖先链。
      for (const candidateId of [...live.keys()]) {
        if (candidateId === id) continue;
        const current = live.get(candidateId)!;
        if (current.permanent || outputValues.has(candidateId)) continue;
        const uses = consumers.get(candidateId)!;
        const laterUse = uses.some(position => position > index);
        const chosen = sourceSpecs.has(candidateId)
          ? decisions.stream.has(candidateId)
          : decisions.drop.has(candidateId);
        if (!laterUse || chosen) {
          const ref = { id: candidateId, epoch: current.epoch };
          if (releaseRef(ref)) release.push(ref);
        }
      }
      release.sort((a, b) => a.id === b.id ? a.epoch - b.epoch : a.id < b.id ? -1 : 1);
      recordPeak(cost.scratchBytes);
    }

    demand(events.length <= MAX_EVENTS, "WORK_LIMIT", `扩展计划的事件数超过 ${MAX_EVENTS}`);
    // 终态：只剩对外输出与常驻源。
    const expectedLive = new Set([...outputValues, ...permanentSources]);
    demand([...live.keys()].every(id => expectedLive.has(id))
      && [...expectedLive].every(id => live.has(id)), "PLAN", "扩展计划退出时的保留值不符");
    const slotBytes = slots.reduce((total, entry) => total + entry.elements * byteWidth(entry.dtype), 0);
    const requiredBytes = sourceBytes + slotBytes + scratchBytes;
    const key = digest(events.map(event => event.kind === "load"
      ? { kind: event.kind, ref: event.ref, slot: event.slot }
      : { kind: event.kind, ref: event.ref, slot: event.slot, args: event.args, release: event.release }));
    return {
      events, slots, slotBytes, peakSlotBytes, requiredBytes,
      logicalPeakBytes, scratchBytes, estimatedVisits,
      recomputeVisits, reloadVisits, sourceBytes,
      permanentSources, streamedSources,
      key,
    };
  }

  function evaluate(kernelPolicy: KernelPolicy, decisions: Decisions): Candidate | null {
    const candidate = build(kernelPolicy, decisions);
    if (candidate.requiredBytes > config.budgetBytes
      || candidate.estimatedVisits > visitBudget) {
      return null;
    }
    return candidate;
  }

  const policies: KernelPolicy[] = config.kernels === "auto"
    ? ["auto", "scalar"]
    : [config.kernels];

  let best: Candidate | null = null;
  let leaves = 0;

  function search(policy: KernelPolicy, streamChoice: boolean[], dropChoice: boolean[], position: number): void {
    if (leaves >= SEARCH_LEAF_LIMIT) {
      return;
    }
    if (position === streamDecisions.length + dropDecisions.length) {
      leaves++;
      const decisions: Decisions = {
        stream: new Set(streamDecisions.filter((_, i) => streamChoice[i])),
        drop: new Set(dropDecisions.filter((_, i) => dropChoice[i])),
      };
      const candidate = evaluate(policy, decisions);
      if (candidate && (best === null
        || candidate.requiredBytes < best.requiredBytes
        || candidate.requiredBytes === best.requiredBytes && candidate.estimatedVisits < best.estimatedVisits
        || candidate.requiredBytes === best.requiredBytes && candidate.estimatedVisits === best.estimatedVisits
          && candidate.key < best.key)) {
        best = candidate;
      }
      return;
    }
    // 先尝试保留（不流式/不释放），再尝试让出，优先给出偏离原图最少的计划。
    const choice = position < streamDecisions.length ? streamChoice : dropChoice;
    const local = position < streamDecisions.length ? position : position - streamDecisions.length;
    search(policy, streamChoice, dropChoice, position + 1);
    if (leaves >= SEARCH_LEAF_LIMIT) {
      return;
    }
    choice[local] = true;
    search(policy, streamChoice, dropChoice, position + 1);
    choice[local] = false;
  }

  for (const policy of policies) {
    if (best !== null) break;
    search(policy, streamDecisions.map(() => false), dropDecisions.map(() => false), 0);
  }

  const selected: Candidate = best ?? (() => {
    // 用最保守的决策（全部保留）复算一份摘要，让拒绝证据可复核，而不是凭申报数字定案。
    const baseline = build(policies[0], { stream: new Set(), drop: new Set() });
    if (baseline.estimatedVisits > visitBudget) {
      throw new WorkbenchError("WORK_LIMIT",
        `计划至少访问 ${baseline.estimatedVisits} 个元素，超过额度 ${visitBudget}`, {
          visitBudget, estimatedVisits: baseline.estimatedVisits, requiredBytes: baseline.requiredBytes,
        });
    }
    throw new WorkbenchError("BUDGET", `需要 ${baseline.requiredBytes} 字节，预算为 ${config.budgetBytes}`, {
      budgetBytes: config.budgetBytes, requiredBytes: baseline.requiredBytes,
      logicalPeakBytes: baseline.logicalPeakBytes, visitBudget, estimatedVisits: baseline.estimatedVisits,
    });
  })();

  const pruned = bound.nodes.filter(({ node }) => !active.has(node.id)).map(({ node }) => node.id);
  const planBody: Omit<Plan, "id"> = {
    engine: ENGINE,
    graphHash: digest(bound.graph),
    inputSpecs: inputSpecs(bound),
    outputs: bound.graph.outputs,
    config: planConfiguration(config),
    strategy: "reuse",
    sources: [...sourceSpecs.keys()].sort(),
    steps: [],
    slots: selected.slots,
    pruned,
    sourceBytes: selected.sourceBytes,
    scratchBytes: selected.scratchBytes,
    slotBytes: selected.slotBytes,
    requiredBytes: selected.requiredBytes,
    logicalPeakBytes: selected.logicalPeakBytes,
    estimatedVisits: selected.estimatedVisits,
    outputElements,
    events: selected.events,
    permanentSources: selected.permanentSources,
    streamedSources: selected.streamedSources,
    recomputeVisits: selected.recomputeVisits,
    reloadVisits: selected.reloadVisits,
    peakSlotBytes: selected.peakSlotBytes,
  };
  return { id: digest(planBody), ...planBody };
}

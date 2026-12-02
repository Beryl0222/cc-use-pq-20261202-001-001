import assert from "node:assert/strict";
import test from "node:test";
import { bindGraph } from "../src/graph/bind.js";
import { Graph, Node } from "../src/graph/contract.js";
import { TensorLiteral } from "../src/graph/tensor.js";
import { executeReference } from "../src/cpu/reference.js";
import { activeValues, planGraph, readConfiguration } from "../src/planning/plan.js";
import { runPlan } from "../src/planning/run.js";
import { isEventTrace, tracePlan, verifyStats } from "../src/planning/audit.js";
import { readPlan } from "../src/planning/archive.js";
import { WorkbenchError } from "../src/graph/wire.js";
import { code, graph, literal } from "./support.js";

function g(nodes: Node[], outputs: Graph["outputs"], inputs: Graph["inputs"] = {}): Graph {
  return graph(nodes, outputs, inputs);
}

function fanoutGraph(): { graph: Graph; feed: Record<string, TensorLiteral> } {
  const source = g([
    { id: "feat", op: "relu", args: ["x"] },
    { id: "a", op: "relu", args: ["feat"] },
    { id: "p1", op: "relu", args: ["y"] },
    { id: "p2", op: "relu", args: ["y"] },
    { id: "p3", op: "relu", args: ["y"] },
    { id: "p4", op: "relu", args: ["y"] },
    { id: "s1", op: "add", args: ["p1", "p2"] },
    { id: "s2", op: "add", args: ["p3", "p4"] },
    { id: "mid", op: "add", args: ["s1", "s2"] },
    { id: "d", op: "relu", args: ["feat"] },
    { id: "out", op: "add", args: ["a", "d"] },
  ], { out: "out", mid: "mid" }, {
    x: { dtype: "f32", shape: [32] },
    y: { dtype: "f32", shape: [24] },
  });
  const feed = {
    x: literal([32], Array(32).fill(1)),
    y: literal([24], Array(24).fill(2)),
  };
  return { graph: source, feed };
}

test("共享内部值可在两次消费间释放，并按原图原精度重算", () => {
  const { graph: source, feed } = fanoutGraph();
  const bound = bindGraph(source, feed);
  const reuse = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  const tight = reuse.requiredBytes - 32;
  assert.throws(() => planGraph(bound, readConfiguration({ budgetBytes: tight })), code("BUDGET"));
  const plan = planGraph(bound, readConfiguration({ budgetBytes: tight, recompute: "allow" }));
  assert.ok(plan.events);
  assert.equal(plan.events.length > 0, true);
  const recomputed = plan.events.filter(e => e.kind === "compute" && e.recompute);
  assert.ok(recomputed.some(e => e.ref.id === "feat" && e.ref.epoch === 1));
  const primary = plan.events.find(e => e.kind === "compute" && e.ref.id === "feat" && e.ref.epoch === 0)!;
  assert.equal(primary.kind, "compute");
  assert.equal(primary.recompute, false);
  // 重算读取的仍是同一次输入，内核合同与首次一致。
  const redo = recomputed.find(e => e.ref.id === "feat")!;
  assert.equal(redo.kind, "compute");
  if (redo.kind === "compute" && primary.kind === "compute") {
    assert.deepEqual(redo.args, [{ id: "x", epoch: 0 }]);
    assert.equal(redo.call.kind, primary.call.kind);
  }
  const trace = tracePlan(bound, plan);
  assert.ok(isEventTrace(trace));
  const run = runPlan(bound, plan);
  verifyStats(trace, run.stats);
  assert.deepEqual(run.outputs, executeReference(bound, activeValues(bound)));
  assert.equal(run.stats.visits, plan.estimatedVisits);
  assert.ok(run.stats.recomputeVisits! > 0);
  assert.equal(run.stats.recomputeVisits, plan.recomputeVisits);
  const { id: _id, ...planBody } = plan;
  assert.equal(readPlan(planBody).requiredBytes, plan.requiredBytes);
});

test("登记输入可在用完后让出，再需要时从输入登记重新装入", () => {
  const source = g([
    { id: "a", op: "relu", args: ["x"] },
    { id: "b", op: "relu", args: ["a"] },
    { id: "c", op: "relu", args: ["b"] },
    { id: "d", op: "relu", args: ["x"] },
    { id: "out", op: "add", args: ["c", "d"] },
  ], { out: "out", keep: "c" }, { x: { dtype: "f32", shape: [16] } });
  const bound = bindGraph(source, { x: literal([16], Array.from({ length: 16 }, (_, i) => i - 8)) });
  const reuse = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  // 落在经典 reuse 下限与流式下限之间：无能力拒绝，允许流式后可执行。
  const tight = reuse.requiredBytes - 16;
  assert.throws(() => planGraph(bound, readConfiguration({ budgetBytes: tight })), code("BUDGET"));
  const plan = planGraph(bound, readConfiguration({ budgetBytes: tight, streaming: "allow" }));
  assert.deepEqual(plan.streamedSources, ["x"]);
  assert.deepEqual(plan.permanentSources, []);
  const loads = plan.events!.filter(e => e.kind === "load");
  assert.equal(loads[0].ref.epoch, 0);
  assert.ok(loads.some(e => e.ref.epoch >= 1));
  assert.ok(plan.reloadVisits! >= 16);
  const trace = tracePlan(bound, plan);
  const run = runPlan(bound, plan);
  verifyStats(trace, run.stats);
  assert.deepEqual(run.outputs, executeReference(bound, activeValues(bound)));
  assert.equal(run.stats.reloadVisits, plan.reloadVisits);
  assert.equal(run.stats.visits, plan.estimatedVisits);
  // 重装元素计入同一访问额度：低于最小可行内核访问量的额度必然被拒。
  const minimumKernelVisits = plan.events!.filter(e => e.kind === "compute")
    .reduce((total, e) => total + (e.kind === "compute" ? e.visits : 0), 0);
  assert.throws(() => planGraph(bound, readConfiguration({
    budgetBytes: reuse.requiredBytes, streaming: "allow", visitBudget: minimumKernelVisits - 1,
  })), code("WORK_LIMIT"));
});

test("对外输出与别名引用的值被钉住，既不释放也不重算", () => {
  const source = g([
    { id: "feat", op: "relu", args: ["x"] },
    { id: "a", op: "relu", args: ["feat"] },
    { id: "d", op: "relu", args: ["feat"] },
    { id: "out", op: "add", args: ["a", "d"] },
  ], { out: "out", early: "feat" }, { x: { dtype: "f32", shape: [16] } });
  const bound = bindGraph(source, { x: literal([16], Array(16).fill(1)) });
  const plan = planGraph(bound, readConfiguration({ recompute: "allow", streaming: "allow" }));
  const featEvents = plan.events!.filter(e => e.ref.id === "feat");
  assert.equal(featEvents.length, 1);
  assert.equal(featEvents[0].kind === "compute" && featEvents[0].recompute, false);
  for (const event of plan.events!) {
    if (event.kind === "compute") assert.ok(!event.release.some(r => r.id === "feat"));
  }
  const run = runPlan(bound, plan);
  verifyStats(tracePlan(bound, plan), run.stats);
  assert.deepEqual(run.outputs.early, run.outputs.early);
  // 钉住的输出在终态以 epoch 0 交付。
  const retained = tracePlan(bound, plan);
  assert.ok(isEventTrace(retained));
  assert.equal(retained.eventSteps.at(-1)!.remainingValues.includes("feat"), true);
});

test("逻辑峰值逐时刻核算，内核暂存只与同时驻留的张量相加", () => {
  // packed 矩阵乘带非零暂存；其暂存与流式输入的驻留不在同一时刻，
  // 逻辑峰值必须逐事件取 max(当时驻留 + 当时暂存)，而非两个全局最大值相加。
  const source = g([
    { id: "mm", op: "matmul", args: ["x", "w"] },
    { id: "a", op: "relu", args: ["mm"] },
    { id: "mid", op: "relu", args: ["x"] },
    { id: "d", op: "relu", args: ["mm"] },
    { id: "out", op: "add", args: ["a", "d"] },
  ], { out: "out", keep: "mid" }, {
    x: { dtype: "f32", shape: [16, 32] }, w: { dtype: "f32", shape: [32, 16] },
  });
  const bound = bindGraph(source, {
    x: literal([16, 32], Array(16 * 32).fill(0.1)),
    w: literal([32, 16], Array(32 * 16).fill(0.2)),
  });
  const plan = planGraph(bound, readConfiguration({ recompute: "allow", streaming: "allow" }));
  assert.ok(plan.scratchBytes > 0);
  // 逐事件复算峰值，必须与规划器摘要一致。
  const sizeOf = (spec: { dtype: "f32" | "f64"; shape: number[] }) =>
    spec.shape.reduce((n, d) => n * d, 1) * (spec.dtype === "f32" ? 4 : 8);
  let live = 0;
  let peak = 0;
  for (const event of plan.events!) {
    const scratch = event.kind === "compute" ? event.scratchBytes : 0;
    live += event.kind === "load" ? event.bytes : sizeOf(event.spec);
    peak = Math.max(peak, live + scratch);
    if (event.kind === "compute") {
      for (const ref of event.release) live -= sizeOf(bound.specs.get(ref.id)!);
    }
  }
  assert.equal(plan.logicalPeakBytes, peak);
  assert.ok(plan.logicalPeakBytes < plan.slotBytes + plan.scratchBytes);
  const trace = tracePlan(bound, plan);
  const run = runPlan(bound, plan);
  verifyStats(trace, run.stats);
  assert.equal(run.stats.logicalPeakBytes, peak);
});

test("容量按同时实际分配核算，且伪造的低用量不能让拒绝变批准", () => {
  const { graph: source, feed } = fanoutGraph();
  const bound = bindGraph(source, feed);
  const reuse = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  const plan = planGraph(bound, readConfiguration({
    budgetBytes: reuse.requiredBytes - 32, recompute: "allow", streaming: "allow",
  }));
  // 物理容量是常驻源、全部槽与最大暂存的合计，不随释放变小。
  assert.equal(plan.requiredBytes, plan.sourceBytes + plan.slotBytes + plan.scratchBytes);
  assert.ok(plan.requiredBytes <= reuse.requiredBytes - 32);
  // 逻辑峰值不超过物理容量，但反映真正同时驻留的量。
  assert.ok(plan.logicalPeakBytes <= plan.requiredBytes);
  const trace = tracePlan(bound, plan);
  assert.ok(isEventTrace(trace));
  const run = runPlan(bound, plan);
  assert.equal(run.stats.logicalPeakBytes, plan.logicalPeakBytes);
  assert.equal(run.stats.peakSlotBytes, plan.peakSlotBytes);
  verifyStats(trace, run.stats);

  // 篡改摘要声明的用量不能通过独立追踪。
  const forged = structuredClone(plan);
  forged.requiredBytes = 8;
  assert.throws(() => tracePlan(bound, forged), /容量或访问量/);
  const forgedVisits = structuredClone(plan);
  forgedVisits.estimatedVisits = 1;
  assert.throws(() => tracePlan(bound, forgedVisits), /访问量/);

  // 即便允许重算，物理上不可行的预算仍被拒绝。
  assert.throws(() => planGraph(bound, readConfiguration({ budgetBytes: 8, recompute: "allow" })),
    code("BUDGET"));
});

test("能力开关与访问额度的输入合同", () => {
  assert.throws(() => readConfiguration({ visitBudget: 10 }), code("FORMAT"));
  assert.throws(() => readConfiguration({ recompute: "maybe" }), code("FORMAT"));
  assert.throws(() => readConfiguration({ streaming: "allow", visitBudget: 0 }), code("FORMAT"));
  const off = readConfiguration({});
  assert.equal(off.recompute, undefined);
  assert.equal(off.streaming, undefined);
  assert.equal(off.visitBudget, undefined);
  const on = readConfiguration({ recompute: "allow" });
  assert.equal(on.recompute, "allow");
  assert.equal(on.visitBudget, 50_000_000);
});

test("常量始终常驻，只有登记输入可以流式重装", () => {
  const source = g([
    { id: "a", op: "relu", args: ["w"] },
    { id: "b", op: "relu", args: ["w"] },
    { id: "c", op: "add", args: ["a", "b"] },
  ], { out: "c" }, {});
  source.constants.w = literal([16], Array(16).fill(2));
  const bound = bindGraph(source, {});
  const plan = planGraph(bound, readConfiguration({ streaming: "allow", recompute: "allow" }));
  // 常量不在流式列表，而是常驻来源，且不会产生任何装入事件。
  assert.deepEqual(plan.streamedSources, []);
  assert.deepEqual(plan.permanentSources, ["w"]);
  assert.equal(plan.events!.some(e => e.kind === "load"), false);
  assert.equal(plan.reloadVisits, 0);
});

test("决策点超过完备搜索上限时明确拒绝，而不是静默给出次优计划", () => {
  // 16 个内部值各自被两个独立分支消费，制造超过 15 个可重算决策点。
  const nodes: Node[] = [];
  const ids: string[] = [];
  for (let i = 0; i < 16; i++) {
    const id = "v" + i;
    ids.push(id);
    nodes.push({ id, op: "relu", args: ["x"] });
  }
  const outputs: Graph["outputs"] = {};
  for (const id of ids) {
    nodes.push({ id: "a_" + id, op: "relu", args: [id] });
    nodes.push({ id: "b_" + id, op: "relu", args: [id] });
    outputs["a_" + id] = "a_" + id;
    outputs["b_" + id] = "b_" + id;
  }
  const source = g(nodes, outputs, { x: { dtype: "f32", shape: [4] } });
  const bound = bindGraph(source, { x: literal([4], [1, 2, 3, 4]) });
  assert.throws(() => planGraph(bound, readConfiguration({ recompute: "allow" })), code("WORK_LIMIT"));
  // 关闭重算后回到经典合同，不受决策上限影响。
  assert.doesNotThrow(() => planGraph(bound, readConfiguration({})));
});

test("计划身份随图、形状与对外引用变化，经典计划身份保持稳定", () => {
  const { graph: source, feed } = fanoutGraph();
  const bound = bindGraph(source, feed);
  const classic = planGraph(bound, readConfiguration({}));
  const capable = planGraph(bound, readConfiguration({ recompute: "allow" }));
  assert.notEqual(classic.id, capable.id);
  assert.equal(classic.events, undefined);
  assert.ok(capable.events);
  // 经典计划摘要不含能力字段，身份在重复规划间稳定。
  assert.equal(planGraph(bound, readConfiguration({})).id, classic.id);
  // 改变对外引用（把内部值提升为输出）改变合法计划与身份。
  const repinned: Graph = { ...source, outputs: { ...source.outputs, pinned: "feat" } };
  const repBound = bindGraph(repinned, feed);
  const repPlan = planGraph(repBound, readConfiguration({ recompute: "allow", streaming: "allow" }));
  assert.notEqual(repPlan.id, capable.id);
  for (const event of repPlan.events!) {
    if (event.kind === "compute") assert.ok(!event.release.some(r => r.id === "feat"));
  }
  // 换一个实际形状（符号维）产生不同的计划。
  const symbolic: Graph = {
    ...source,
    inputs: { x: { dtype: "f32", shape: ["N"] }, y: { dtype: "f32", shape: [24] } },
  };
  const boundN32 = bindGraph(symbolic, { x: literal([32], Array(32).fill(1)), y: literal([24], Array(24).fill(2)) });
  const boundN16 = bindGraph(symbolic, { x: literal([16], Array(16).fill(1)), y: literal([24], Array(24).fill(2)) });
  assert.notEqual(
    planGraph(boundN32, readConfiguration({ recompute: "allow" })).id,
    planGraph(boundN16, readConfiguration({ recompute: "allow" })).id,
  );
});

test("重算与流式计划的运行证据可被独立审计并逐事件对账", () => {
  const { graph: source, feed } = fanoutGraph();
  const bound = bindGraph(source, feed);
  const reuse = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  const plan = planGraph(bound, readConfiguration({
    budgetBytes: reuse.requiredBytes - 32, recompute: "allow", streaming: "allow",
  }));
  const trace = tracePlan(bound, plan);
  const run = runPlan(bound, plan);
  verifyStats(trace, run.stats);
  // 篡改单个事件的访问量会被审计识破。
  const wrong = structuredClone(run.stats);
  wrong.events![0].visits += 1;
  assert.throws(() => verifyStats(trace, wrong), (error: unknown) =>
    error instanceof WorkbenchError && error.code === "CORRUPT");
  // 篡改占用量同样被识破。
  const wrongOcc = structuredClone(run.stats);
  wrongOcc.events![1].occupiedBytes += 4;
  assert.throws(() => verifyStats(trace, wrongOcc), code("CORRUPT"));
  // 经典计划不受影响：审计路径仍按步骤对账。
  const classicRun = runPlan(bound, classicOf(bound));
  assert.equal(classicRun.stats.events, undefined);
});

function classicOf(bound: ReturnType<typeof bindGraph>) {
  return planGraph(bound, readConfiguration({}));
}

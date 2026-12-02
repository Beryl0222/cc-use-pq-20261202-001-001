import assert from "node:assert/strict";
import test from "node:test";
import { bindGraph } from "../src/graph/bind.js";
import { Graph, Node } from "../src/graph/contract.js";
import { TensorLiteral } from "../src/graph/tensor.js";
import { readPlan } from "../src/planning/archive.js";
import { planGraph, readConfiguration } from "../src/planning/plan.js";
import { tracePlan } from "../src/planning/audit.js";
import { Workbench } from "../src/workbench/workbench.js";
import { code, graph, literal, registered, temporary } from "./support.js";

function fanout(): { graph: Graph; feed: Record<string, TensorLiteral> } {
  const nodes: Node[] = [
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
  ];
  const source = graph(nodes, { out: "out", mid: "mid" }, {
    x: { dtype: "f32", shape: [32] },
    y: { dtype: "f32", shape: [24] },
  });
  return {
    graph: source,
    feed: { x: literal([32], Array(32).fill(1)), y: literal([24], Array(24).fill(2)) },
  };
}

test("扩展计划经登记、运行、审计、回放与校准全链路可查回", t => {
  const home = temporary(t);
  const bench = new Workbench(home);
  const { graph: source, feed } = fanout();
  bench.registerGraph(source);
  const ref = { id: source.id, version: source.version };
  const input = bench.registerInput(ref, feed);
  const reuse = bench.registerPlan(input.id, { buffers: "reuse" });
  const tight = reuse.value.requiredBytes - 32;
  assert.throws(() => bench.registerPlan(input.id, { budgetBytes: tight }), code("BUDGET"));
  const plan = bench.registerPlan(input.id, {
    budgetBytes: tight, recompute: "allow", streaming: "allow",
  });
  assert.ok(Array.isArray(plan.value.events) && plan.value.events.length > 0);
  // 归档回读保留同一身份与事件合同。
  assert.deepEqual(bench.getPlan(plan.id).events, plan.value.events);
  const run = bench.run(input.id, plan.id);
  assert.ok(Array.isArray(run.value.stats.events));
  assert.equal(bench.auditRun(run.id).verified, true);
  assert.equal(bench.replayRun(run.id).matched, true);
  const calibration = bench.calibrate(input.id, plan.id, { absolute: 0, relative: 0 });
  assert.equal(calibration.value.passed, true);
  // 同图同形的不同值可共享计划登记，输出随输入变化且仍可审计。
  const otherFeed = {
    x: literal([32], Array(32).fill(-2)),
    y: literal([24], Array(24).fill(3)),
  };
  const other = bench.registerInput(ref, otherFeed);
  const otherRun = bench.run(other.id, plan.id);
  assert.notDeepEqual(otherRun.value.outputs, run.value.outputs);
  assert.equal(bench.auditRun(otherRun.id).verified, true);
});

test("独立追踪器拒绝篡改事件槽、释放钉住值或伪造 epoch 的扩展计划", () => {
  const { graph: source, feed } = fanout();
  const bound = bindGraph(source, feed);
  const reuse = planGraph(bound, readConfiguration({ buffers: "reuse" }));
  const plan = planGraph(bound, readConfiguration({
    budgetBytes: reuse.requiredBytes - 32, recompute: "allow", streaming: "allow",
  }));
  // 健全计划先通过追踪与归档解码。
  tracePlan(bound, plan);
  const { id: _id, ...planBody } = plan;
  readPlan(planBody);

  // 1) 两个事件占用同一个仍活跃的槽 → 覆盖在用值。
  const overlap = structuredClone(plan);
  overlap.events![1].slot = overlap.events![0].slot;
  assert.throws(() => tracePlan(bound, overlap), /覆盖仍在使用/);

  // 2) 释放被对外输出钉住的值。
  const pinned = structuredClone(plan);
  const target = pinned.events!.find(e => e.kind === "compute")!;
  if (target.kind === "compute") target.release.push({ id: "mid", epoch: 0 });
  assert.throws(() => tracePlan(bound, pinned), /钉住|常驻/);

  // 3) 消费者读取一个不存在的物化编号。
  const badRead = structuredClone(plan);
  const consumer = badRead.events!.find(e => e.kind === "compute" && e.args.length > 0)!;
  if (consumer.kind === "compute") consumer.args[0] = { id: consumer.args[0].id, epoch: 99 };
  assert.throws(() => tracePlan(bound, badRead), /不在场/);

  // 4) 重算事件缺少对应的首次计算。
  const orphan = structuredClone(plan);
  const recompute = orphan.events!.find(e => e.kind === "compute" && e.recompute);
  if (recompute && recompute.kind === "compute") {
    recompute.recompute = false;
    recompute.ref = { ...recompute.ref, epoch: 0 };
    assert.throws(() => tracePlan(bound, orphan), /首次计算不唯一|编号/);
  }

  // 5) 归档解码器拒绝字段不自洽的事件计划。
  const corrupt = structuredClone(planBody);
  corrupt.estimatedVisits = 1;
  assert.throws(() => readPlan(corrupt), code("CORRUPT"));
});

test("扩展能力不改变既有计划的登记身份与运行合同", t => {
  const { bench, input } = registered(t);
  const before = bench.registerPlan(input.id, { budgetBytes: 80 });
  assert.equal(before.value.events, undefined);
  assert.equal(before.value.recomputeVisits, undefined);
  assert.equal(before.value.streamedSources, undefined);
  const again = bench.registerPlan(input.id, { budgetBytes: 80 });
  assert.equal(again.id, before.id);
  const run = bench.run(input.id, before.id);
  assert.equal(run.value.stats.events, undefined);
  assert.ok(run.value.stats.steps.length > 0);
  assert.equal(bench.auditRun(run.id).verified, true);
});

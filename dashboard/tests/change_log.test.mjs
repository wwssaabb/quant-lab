// 变更对比模块的独立测试（Node 内置 test runner）。
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { makeSnapshot, diffSnapshots, fmt, groupMetricChanges, describeParams, METRIC_SPECS,
  appendHistory, loadHistory, removeHistory, clearHistory, HISTORY_LIMIT } from '../src/change_log.js'

// Node 无 localStorage，提供内存 mock 供历史记录测试使用
const store = new Map()
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
  clear: () => store.clear(),
}

const specs = {
  capital: { label: '初始资金', unit: '元' },
  cta_fast: { label: 'CTA 快线', unit: '日' },
  auto_select: { label: '训练窗选参', type: 'bool' },
}

function payload(annualReturn, ctaFast = 20) {
  return {
    meta: {
      strategy_params: { capital: 100000, cta_fast: ctaFast, auto_select: true },
      strategy_params_label: 'test',
    },
    strategies: {
      cta: {
        metrics: {
          annual_return: annualReturn, total_return: 0.5, sharpe: 0.8,
          max_drawdown: -0.2, calmar: 0.6, annual_vol: 0.15,
        },
        oos: { in_sample_sharpe: 0.7, out_sample_sharpe: 0.9, decay: 0.2 },
      },
    },
    walkforward: { folds: [1, 2, 3] },
    quality_gate: { verdict: 'PASS' },
  }
}

const range = { start: 2018, end: 2025, scope: 'universe' }

test('fmt 正确处理百分比与数值', () => {
  assert.equal(fmt(0.1234, 'pct'), '12.34%')
  assert.equal(fmt(0.8, 'num'), '0.800')
  assert.equal(fmt(null, 'pct'), '—')
})

test('makeSnapshot 只保留精简结果', () => {
  const s = makeSnapshot(payload(0.1), specs, range)
  assert.equal(s.params.cta_fast, 20)
  assert.equal(s.strategies.cta.annual_return, 0.1)
  assert.equal(s.strategies.cta.oos.out_sample_sharpe, 0.9)
  assert.equal(s.folds, 3)
})

test('diffSnapshots 识别参数变化并格式化显示', () => {
  const prev = makeSnapshot(payload(0.1, 20), specs, range)
  const curr = makeSnapshot(payload(0.12, 30), specs, range)
  const d = diffSnapshots(prev, curr, specs)
  const fast = d.paramChanges.find(c => c.key === 'cta_fast')
  assert.deepEqual(fast, { key: 'cta_fast', label: 'CTA 快线', old: '20日', new: '30日' })
  assert.equal(d.paramChanges.some(c => c.key === 'capital'), false)
  assert.equal(d.paramChanges.some(c => c.key === 'auto_select'), false)
})

test('diffSnapshots 识别指标变化与改善方向', () => {
  const prev = makeSnapshot(payload(0.10), specs, range)
  const curr = makeSnapshot(payload(0.12), specs, range)
  const d = diffSnapshots(prev, curr, specs)
  const ar = d.metricChanges.find(c => c.label === '年化收益')
  assert.equal(ar.old, '10.00%')
  assert.equal(ar.new, '12.00%')
  assert.equal(ar.delta, '2.00%')
  assert.equal(ar.improved, true)
})

test('指标恶化时 improved 为 false，波动率越低越好', () => {
  const p1 = payload(0.10), p2 = payload(0.08)
  p2.strategies.cta.metrics.annual_vol = 0.2  // 从 0.15 升到 0.2，变差
  const d = diffSnapshots(makeSnapshot(p1, specs, range), makeSnapshot(p2, specs, range), specs)
  const ret = d.metricChanges.find(c => c.label === '年化收益')
  const vol = d.metricChanges.find(c => c.label === '年化波动')
  assert.equal(ret.improved, false)
  assert.equal(vol.improved, false)
})

test('rising 表示数值增减方向，与 improved 策略好坏解耦', () => {
  // 年化波动上升：数值增长(rising=true) 但策略变差(improved=false)
  const p1 = payload(0.10), p2 = payload(0.10)
  p2.strategies.cta.metrics.annual_vol = 0.2
  const d = diffSnapshots(makeSnapshot(p1, specs, range), makeSnapshot(p2, specs, range), specs)
  const vol = d.metricChanges.find(c => c.label === '年化波动')
  assert.equal(vol.rising, true)      // 数值升高 → 红色
  assert.equal(vol.improved, false)   // 波动变大是变差
  // 年化收益下降：数值降低(rising=false) 且策略变差
  const p3 = payload(0.08)
  const d2 = diffSnapshots(makeSnapshot(p1, specs, range), makeSnapshot(p3, specs, range), specs)
  const ret = d2.metricChanges.find(c => c.label === '年化收益')
  assert.equal(ret.rising, false)     // 数值降低 → 绿色
  assert.equal(ret.improved, false)
})

test('groupMetricChanges 按策略分块且顺序固定', () => {
  const changes = [
    { strategyKey: 'factor', strategy: '多因子选股', label: 'Sharpe', rising: true },
    { strategyKey: 'cta', strategy: 'CTA 趋势', label: '年化收益', rising: false },
    { strategyKey: 'cta', strategy: 'CTA 趋势', label: 'Calmar', rising: true },
  ]
  const groups = groupMetricChanges(changes)
  assert.equal(groups.length, 2)
  assert.equal(groups[0].key, 'cta')       // 固定顺序 CTA 在前
  assert.equal(groups[0].items.length, 2)
  assert.equal(groups[1].key, 'factor')
  assert.equal(groups[1].items.length, 1)
  // 无变化的策略不出现
  assert.equal(groupMetricChanges([]).length, 0)
})

test('describeParams 为历史详情生成中文名与格式化值', () => {
  const rows = describeParams({ capital: 100000, cta_fast: 20, auto_select: true }, specs)
  assert.deepEqual(rows, [
    { key: 'capital', label: '初始资金', value: '¥100,000' },
    { key: 'cta_fast', label: 'CTA 快线', value: '20日' },
    { key: 'auto_select', label: '训练窗选参', value: '开' },
  ])
  assert.deepEqual(describeParams(null, specs), [])
})

test('区间变化被单独标记', () => {
  const prev = makeSnapshot(payload(0.1), specs, range)
  const curr = makeSnapshot(payload(0.1), specs, { ...range, end: 2026 })
  const d = diffSnapshots(prev, curr, specs)
  assert.equal(d.rangeChanged, true)
  assert.equal(d.paramChanges.length, 0)
})

test('无上一次时返回 null', () => {
  assert.equal(diffSnapshots(null, makeSnapshot(payload(0.1), specs, range), specs), null)
})

test('历史记录：追加/加载/删除/清空，新记录在前', () => {
  clearHistory()
  const s1 = makeSnapshot(payload(0.1), specs, range)
  const s2 = makeSnapshot(payload(0.12), specs, range)
  const d2 = diffSnapshots(s1, s2, specs)
  appendHistory({ snapshot: s1, diff: null })
  appendHistory({ snapshot: s2, diff: d2 })
  let list = loadHistory()
  assert.equal(list.length, 2)
  assert.equal(list[0].snapshot.id, s2.id)  // 最新在前
  // 删除指定 id
  list = removeHistory(s2.id)
  assert.equal(list.length, 1)
  assert.equal(list[0].snapshot.id, s1.id)
  // 清空
  assert.equal(clearHistory().length, 0)
  assert.equal(loadHistory().length, 0)
})

test('历史记录：超过上限时截断到 HISTORY_LIMIT', () => {
  clearHistory()
  for (let i = 0; i < HISTORY_LIMIT + 5; i++) {
    appendHistory({ snapshot: { ...makeSnapshot(payload(0.1), specs, range), id: 'id-' + i }, diff: null })
  }
  const list = loadHistory()
  assert.equal(list.length, HISTORY_LIMIT)
  assert.equal(list[0].snapshot.id, 'id-' + (HISTORY_LIMIT + 4))  // 最新保留
})

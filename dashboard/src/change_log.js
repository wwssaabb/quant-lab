// 计算变更对比与历史记录：保存每次请求的参数与结果，计算相邻变化。
// 纯函数模块，便于独立测试；不依赖 Vue。

export const STORAGE_KEY = 'quantlab:last-run'     // 上一次快照（用于相邻对比基线）
export const HISTORY_KEY = 'quantlab:history'       // 计算历史列表
export const HISTORY_LIMIT = 30                     // 最多保留条数，防止 localStorage 超限

// 关注的绩效指标：key -> { label, format, better }
export const METRIC_SPECS = {
  annual_return: { label: '年化收益', format: 'pct', better: 'high' },
  total_return: { label: '累计收益', format: 'pct', better: 'high' },
  sharpe: { label: 'Sharpe', format: 'num', better: 'high' },
  max_drawdown: { label: '最大回撤', format: 'pct', better: 'high' }, // 值为负，越大(越接近0)越好
  calmar: { label: 'Calmar', format: 'num', better: 'high' },
  annual_vol: { label: '年化波动', format: 'pct', better: 'low' },
}

export const STRATEGY_LABELS = {
  cta: 'CTA 趋势', meanrev: '均值回归', factor: '多因子选股',
}

export function fmt(value, format) {
  if (value == null || isNaN(value)) return '—'
  if (format === 'pct') return (Number(value) * 100).toFixed(2) + '%'
  return Number(value).toFixed(3)
}

// 从 payload 提取一份精简快照（参数 + 关键结果），避免存整个大 JSON
export function makeSnapshot(payload, specs, range) {
  if (!payload || !payload.meta) return null
  const strategies = {}
  for (const [key, s] of Object.entries(payload.strategies || {})) {
    strategies[key] = { ...(s.metrics || {}), oos: { ...(s.oos || {}) } }
  }
  return {
    id: Date.now() + '-' + Math.random().toString(36).slice(2, 7),
    ts: new Date().toLocaleString('zh-CN', { hour12: false }),
    range: { start: range.start, end: range.end, scope: range.scope },
    params: { ...(payload.meta.strategy_params || {}) },
    paramsLabel: payload.meta.strategy_params_label || '',
    strategies,
    qualityVerdict: payload.quality_gate?.verdict || '',
    folds: payload.walkforward?.folds?.length || 0,
    cacheHit: payload.meta?.cache_hit || '',
  }
}

function paramDisplay(key, value, specs) {
  const spec = specs?.[key]
  if (spec?.type === 'bool') return value ? '开' : '关'
  if (key === 'capital') return '¥' + Number(value).toLocaleString()
  return String(value) + (spec?.unit || '')
}

// 历史详情：把快照参数展开为带中文名与单位的列表（纯函数，便于测试）
export function describeParams(params, specs) {
  return Object.entries(params || {}).map(([key, value]) => ({
    key,
    label: specs?.[key]?.label || key,
    value: paramDisplay(key, value, specs),
  }))
}

// 计算本次相对上次的变更：参数 diff + 指标 diff
export function diffSnapshots(prev, curr, specs) {
  if (!prev || !curr) return null
  const paramChanges = []
  const allParamKeys = new Set([...Object.keys(prev.params || {}), ...Object.keys(curr.params || {})])
  for (const key of allParamKeys) {
    const a = prev.params?.[key], b = curr.params?.[key]
    if (a === b) continue
    paramChanges.push({
      key,
      label: specs?.[key]?.label || key,
      old: paramDisplay(key, a, specs),
      new: paramDisplay(key, b, specs),
    })
  }

  const metricChanges = []
  for (const [skey, sLabel] of Object.entries(STRATEGY_LABELS)) {
    const oldS = prev.strategies?.[skey], newS = curr.strategies?.[skey]
    if (!oldS || !newS) continue
    for (const [mkey, spec] of Object.entries(METRIC_SPECS)) {
      const a = oldS[mkey], b = newS[mkey]
      if (a == null || b == null || Math.abs(a - b) < 1e-9) continue
      const delta = b - a
      // improved：策略好坏语义（回撤越接近0越好）
      const improved = spec.better === 'high' ? delta > 0 : delta < 0
      // rising：纯数值增减方向，用于红涨绿跌着色
      const rising = delta > 0
      metricChanges.push({
        strategy: sLabel,
        strategyKey: skey,
        label: spec.label,
        old: fmt(a, spec.format),
        new: fmt(b, spec.format),
        delta: fmt(Math.abs(delta), spec.format),
        rising,
        improved,
      })
    }
    const oa = oldS.oos?.out_sample_sharpe, ob = newS.oos?.out_sample_sharpe
    if (oa != null && ob != null && Math.abs(oa - ob) >= 1e-9) {
      const delta = ob - oa
      metricChanges.push({
        strategy: sLabel, strategyKey: skey, label: '样本外 Sharpe',
        old: fmt(oa, 'num'), new: fmt(ob, 'num'),
        delta: fmt(Math.abs(delta), 'num'),
        rising: delta > 0, improved: delta > 0,
      })
    }
  }

  const rangeChanged = JSON.stringify(prev.range) !== JSON.stringify(curr.range)
  return { paramChanges, metricChanges, rangeChanged, prevTs: prev.ts, currTs: curr.ts }
}

// 把结果变动按策略分块，便于界面分区展示；只保留有变化的策略，顺序固定
export function groupMetricChanges(metricChanges) {
  const groups = []
  for (const [key, label] of Object.entries(STRATEGY_LABELS)) {
    const items = (metricChanges || []).filter((c) => c.strategyKey === key)
    if (items.length) groups.push({ key, label, items })
  }
  return groups
}

// ---- 上一次快照（相邻对比基线）----
export function loadLast() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? JSON.parse(raw) : null
  } catch (e) {
    return null
  }
}

export function saveLast(snapshot) {
  try {
    if (snapshot) localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot))
  } catch (e) {
    // localStorage 不可用时静默降级，不影响回测
  }
}

// ---- 计算历史列表 ----
export function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY)
    const arr = raw ? JSON.parse(raw) : []
    return Array.isArray(arr) ? arr : []
  } catch (e) {
    return []
  }
}

function persistHistory(list) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list))
    return true
  } catch (e) {
    return false
  }
}

// 追加一条历史记录：{ snapshot, diff }；新记录放最前，超出上限截断
export function appendHistory(entry) {
  if (!entry || !entry.snapshot) return loadHistory()
  const list = loadHistory()
  list.unshift(entry)
  const trimmed = list.slice(0, HISTORY_LIMIT)
  persistHistory(trimmed)
  return trimmed
}

export function removeHistory(id) {
  const list = loadHistory().filter((e) => e.snapshot?.id !== id && e.id !== id)
  persistHistory(list)
  return list
}

export function clearHistory() {
  try { localStorage.removeItem(HISTORY_KEY) } catch (e) { /* 忽略 */ }
  return []
}

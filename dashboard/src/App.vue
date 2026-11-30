<script setup>
import { ref, onMounted, computed, nextTick, watch } from 'vue'
import echarts from './echarts.js'
import sampleData from './data.json'
import universeData from './universe_data.json'
import { STRATEGY_DOCS } from './strategy_docs.js'
import { apiUrl } from './api.js'
import { makeSnapshot, diffSnapshots, groupMetricChanges, describeParams, loadLast, saveLast,
  loadHistory, appendHistory, removeHistory, clearHistory } from './change_log.js'

const DATASETS = {
  sample: { label: '样本池(5只)', data: sampleData },
  // 标的数取真实统计，不再写死静态快照数字（历史写死的 4945 与实际入回测数不一致）
  universe: { label: `全市场(${universeData.meta.n_stocks}只)`, data: universeData },
}
const scope = ref('universe')  // 默认展示全市场

// ---- 区间选择与服务重算 ----
const availableYears = ref([])
const startYear = ref(2018)
const endYear = ref(2025)
const recomputing = ref(false)
const recomputeMsg = ref('')
const apiOnline = ref(false)

// 变更对比：上次参数/结果的快照与本次差异（localStorage 持久化，跨刷新保留）
const lastSnapshot = ref(loadLast())
const changeDiff = ref(null)
const changeTab = ref('diff')  // 'diff' 对比 | 'history' 历史
// 计算历史：每次请求的参数/结果/变动（新→旧），支持删除单条与清空
const calcHistory = ref(loadHistory())
// 手风琴：同一个时刻只展开一条历史详情
const expandedHistoryId = ref(null)
function toggleHistoryDetail(id) {
  expandedHistoryId.value = expandedHistoryId.value === id ? null : id
}
function historyParams(h) {
  return describeParams(h?.snapshot?.params, paramSpecs.value)
}
function historyMetricGroups(h) {
  return groupMetricChanges(h?.diff?.metricChanges || [])
}

// 滚动窗口数据（来自 /api/recompute），优先于静态 JSON
const livePayload = ref(null)

// ---- 策略参数动态调节 ----
const showParams = ref(false)
const paramSpecs = ref({})
const editableParams = ref({})
const currentParamsLabel = ref('')
// 顶部资金量与参数面板实时联动：面板改了立刻反映，无需等重算
const effectiveCapital = computed(() => {
  const v = editableParams.value?.capital
  return Number(v) > 0 ? Number(v) : Number(meta.value?.capital || 100000)
})

// 初始资金手动输入：顶部口径条与参数面板共用 editableParams.capital 作为唯一事实源。
// 输入过程中用字符串草稿，避免中间态（空串/半截数字）污染回测参数；失焦时统一校验夹取。
const capitalEditing = ref(false)
const capitalDraft = ref('')
function capitalBounds() {
  const s = paramSpecs.value?.capital || {}
  return { min: Number(s.min) || 10000, max: Number(s.max) || 10000000 }
}
function normalizeCapital(raw) {
  const cleaned = String(raw ?? '').replace(/[,，¥\s]/g, '')
  if (cleaned === '' || !Number.isFinite(Number(cleaned))) return null
  const { min, max } = capitalBounds()
  return Math.max(min, Math.min(max, Math.round(Number(cleaned))))
}
function onCapitalInput(raw) {
  capitalDraft.value = raw
  const n = normalizeCapital(raw)
  if (n != null) editableParams.value.capital = n
}
function commitCapital(raw) {
  const n = normalizeCapital(raw)
  capitalDraft.value = n == null ? String(effectiveCapital.value) : String(n)
  if (n != null) editableParams.value.capital = n
}
// watch 延后到 meta 声明之后注册：源表达式含 meta，注册即触发求值，过早会 TDZ
function syncCapitalDraft() {
  watch(effectiveCapital, (v) => {
    if (!capitalEditing.value) capitalDraft.value = String(v)
  })
}

async function loadParams() {
  try {
    const r = await fetch(apiUrl('/params'))
    const j = await r.json()
    paramSpecs.value = j.specs || {}
    editableParams.value = { ...(j.defaults || {}) }
    currentParamsLabel.value = '默认参数（训练窗自动选参）'
  } catch (e) {
    // 服务未启动时保持默认
  }
}

async function applyParams() {
  const query = new URLSearchParams({
    start: startYear.value, end: endYear.value,
    scope: scope.value,
    params_json: JSON.stringify(editableParams.value),
  })
  recomputing.value = true
  recomputeMsg.value = ''
  try {
    const r = await fetch(apiUrl(`/recompute?${query}`))
    const j = await r.json()
    if (!r.ok) throw new Error(j.error || '重算失败')
    livePayload.value = j
    recordChange(j)
    currentParamsLabel.value = j.meta.strategy_params_label || '自定义参数'
    const hitNote = j.meta.cache_hit === 'payload' ? '（整区间缓存命中）'
      : (j.meta.fold_cache_hits > 0 ? `（${j.meta.fold_cache_hits} 折缓存命中）` : '')
    recomputeMsg.value = `已按自定义参数重算：${j.walkforward.folds.length} 折，用时 ${j.meta.elapsed_sec}s${hitNote}`
    await nextTick()
    renderNav(); if (ddChart) renderDrawdown(); renderFactor(); renderWF()
  } catch (e) {
    recomputeMsg.value = '参数重算失败：' + (e.message || '未知错误')
  } finally {
    recomputing.value = false
  }
}

// ---- 按策略选股 ----
const showPicks = ref(false)
const picksData = ref(null)
const picksLoading = ref(false)
const picksTopn = ref(20)
const picksStrategy = ref('factor')
const picksMsg = ref('')

async function loadPicks() {
  if (!apiOnline.value) return
  picksLoading.value = true
  picksMsg.value = ''
  try {
    const r = await fetch(apiUrl(`/picks?topn=${picksTopn.value}`))
    const j = await r.json()
    if (!r.ok) throw new Error(j.error || '选股失败')
    picksData.value = j
    picksMsg.value = `截面日期 ${j.as_of} · 标的池 ${j.universe_size} 只`
  } catch (e) {
    picksMsg.value = '选股失败：' + (e.message || '未知错误')
  } finally {
    picksLoading.value = false
  }
}

async function loadYears() {
  try {
    const r = await fetch(apiUrl('/years'))
    if (!r.ok) throw new Error('api offline')
    const j = await r.json()
    availableYears.value = j.years
    startYear.value = Number(j.default_start)
    endYear.value = Number(j.default_end)
    apiOnline.value = true
    // 先加载参数规格，再自动重算，保证默认参数口径一致
    await loadParams()
    await recompute()
  } catch (e) {
    apiOnline.value = false
    recomputeMsg.value = '计算服务未启动，展示静态数据（区间选择不可用）'
  }
}

// 每次成功重算后：与上一次快照对比，记录参数/结果变化，再保存本次快照供下次对比
function recordChange(payload) {
  const snap = makeSnapshot(payload, paramSpecs.value, {
    start: startYear.value, end: endYear.value, scope: scope.value,
  })
  if (!snap) return
  const diff = diffSnapshots(lastSnapshot.value, snap, paramSpecs.value)
  changeDiff.value = diff
  lastSnapshot.value = snap
  saveLast(snap)
  // 追加计算历史：参数 + 结果快照 + 相对上一次的变动
  calcHistory.value = appendHistory({ snapshot: snap, diff })
}

// 历史记录操作：删除单条 / 清空全部
function deleteHistory(id) {
  calcHistory.value = removeHistory(id)
  if (expandedHistoryId.value === id) expandedHistoryId.value = null
}
function wipeHistory() {
  calcHistory.value = clearHistory()
  expandedHistoryId.value = null
}

// 重算期间：当前编辑参数相对上次快照的变化（让用户实时看到参数变了什么）
const pendingParamChanges = computed(() => {
  const base = lastSnapshot.value?.params
  const cur = editableParams.value
  if (!base || !cur || !Object.keys(cur).length) return []
  const changes = []
  for (const [key, spec] of Object.entries(paramSpecs.value || {})) {
    const a = base[key], b = cur[key]
    if (a === b || b === undefined) continue
    const display = (v) => spec?.type === 'bool' ? (v ? '开' : '关')
      : key === 'capital' ? '¥' + Number(v).toLocaleString()
      : String(v) + (spec?.unit || '')
    changes.push({ key, label: spec?.label || key, old: display(a), new: display(b) })
  }
  return changes
})

async function recompute() {
  if (!apiOnline.value) return
  recomputing.value = true
  recomputeMsg.value = ''
  try {
    const q = new URLSearchParams({
      start: startYear.value, end: endYear.value, scope: scope.value,
      params_json: JSON.stringify(editableParams.value),
    })
    const r = await fetch(apiUrl(`/recompute?${q}`))
    const j = await r.json()
    if (!r.ok) throw new Error(j.error || '重算失败')
    livePayload.value = j
    recordChange(j)
    const hitNote = j.meta.cache_hit === 'payload' ? '（整区间缓存命中）'
      : (j.meta.fold_cache_hits > 0 ? `（${j.meta.fold_cache_hits} 折缓存命中）` : '')
    recomputeMsg.value = `已按 ${startYear.value}–${endYear.value} 重算：${j.walkforward.folds.length} 折滚动窗口，用时 ${j.meta.elapsed_sec}s${hitNote}`
    await nextTick()  // 等 v-if 面板插入 DOM 后再初始化图表
    renderNav(); if (ddChart) renderDrawdown(); renderFactor(); renderWF()
  } catch (e) {
    recomputeMsg.value = '重算失败：' + (e.message || '未知错误')
  } finally {
    recomputing.value = false
  }
}

const STRAT_META = {
  cta: { label: 'CTA 趋势', color: '#f5a623', en: 'TREND / MOMENTUM' },
  meanrev: { label: '均值回归', color: '#5eb0ef', en: 'MEAN REVERSION' },
  factor: { label: '多因子选股', color: '#b692f6', en: 'MULTI-FACTOR' },
}

const data = computed(() => livePayload.value || DATASETS[scope.value].data)
const meta = computed(() => data.value.meta)
syncCapitalDraft()  // meta 已声明，现在注册 watch 安全
const strategies = computed(() => data.value.strategies)
// 结果变动按策略分块（CTA / 均值回归 / 多因子），只保留有变化的策略
const metricGroups = computed(() => groupMetricChanges(changeDiff.value?.metricChanges || []))
const factorResearch = computed(() => data.value.factor_research || {})
const qualityGate = computed(() => data.value.quality_gate)
const riskElements = computed(() => data.value.risk_elements)
const walkforward = computed(() => data.value.walkforward || null)
const sampleNote = computed(() => data.value.data_sample || null)
const showSample = ref(false)  // 样本说明默认收起（内容较多）

// 稳定盈利策略研究：五候选的样本外验收读数（来自 /api/stable，独立于重算参数）
const stableReport = ref(null)
const stableTab = ref('candidates')  // candidates | gate | gaps
function verdictClass(v) {
  return v === '通过' ? 'ok' : (v === '淘汰' ? 'bad' : 'warn')
}
function fourLabel(name) {
  return ({ oos: '样本外', sensitivity: '参数敏感', random: '随机对照', cost: '成本敏感' })[name] || name
}
async function loadStable() {
  try {
    const r = await fetch(apiUrl('/stable'))
    if (!r.ok) return
    stableReport.value = await r.json()
  } catch (e) {
    // 服务未启动时该板块不展示，不影响主看盘
  }
}

const navChartEl = ref(null)
const ddChartEl = ref(null)
const factorChartEl = ref(null)
const activeStrategy = ref('cta')
const activeDoc = ref('factor')
const showDocs = ref(false)  // 详情默认收起，避免首屏过长

// 按当前数据范围取对应模式的步骤
const docSteps = computed(() => {
  const mode = scope.value === 'universe' ? 'universe' : 'sample'
  return STRATEGY_DOCS[activeDoc.value].modes[mode]
})
const currentDoc = computed(() => STRATEGY_DOCS[activeDoc.value])
const now = new Date().toLocaleString('zh-CN', { hour12: false })

const colors = computed(() => STRAT_META)
const pct = (v) => (v == null || isNaN(v) ? '—' : (v * 100).toFixed(2) + '%')
const num = (v, d = 3) => (v == null || isNaN(v) ? '—' : Number(v).toFixed(d))

const navCurves = computed(() => Object.entries(strategies.value).map(([k, v]) => ({
  name: STRAT_META[k].label,
  color: STRAT_META[k].color,
  data: v.nav_curve.map(p => [p.date, p.nav]),
})))
const dates = computed(() => strategies.value.cta.nav_curve.map(p => p.date))

function baseChartOption() {
  return {
    backgroundColor: 'transparent',
    animationDuration: 700,
    textStyle: { fontFamily: "'IBM Plex Mono', monospace", color: '#8b929e', fontSize: 14 },
    grid: { left: 62, right: 18, top: 28, bottom: 30 },
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#1b1e23',
      borderColor: 'rgba(232,234,237,0.2)',
      textStyle: { color: '#e8eaed', fontFamily: "'IBM Plex Mono', monospace", fontSize: 14 },
    },
  }
}

function renderNav() {
  const chart = navChart || echarts.init(navChartEl.value)
  navChart = chart
  const opt = baseChartOption()
  opt.legend = {
    data: navCurves.value.map(s => s.name), top: 0, right: 10,
    textStyle: { color: '#8b929e', fontSize: 14 }, itemWidth: 14, itemHeight: 3,
  }
  opt.xAxis = { type: 'category', data: dates.value, boundaryGap: false, axisLine: { lineStyle: { color: 'rgba(232,234,237,0.2)' } }, axisLabel: { color: '#5a616d', fontSize: 13 } }
  opt.yAxis = { type: 'value', scale: true, axisLine: { show: false }, splitLine: { lineStyle: { color: 'rgba(232,234,237,0.07)' } }, axisLabel: { color: '#5a616d', fontSize: 13, formatter: v => v.toFixed(2) } }
  opt.series = navCurves.value.map(s => ({
    name: s.name, type: 'line', data: s.data, showSymbol: false,
    lineStyle: { width: 1.8, color: s.color }, itemStyle: { color: s.color },
    smooth: 0.15,
  }))
  chart.setOption(opt, true)
  window.addEventListener('resize', () => chart.resize())
}

function renderDrawdown() {
  const chart = ddChart || echarts.init(ddChartEl.value)
  const opt = baseChartOption()
  const s = strategies.value[activeStrategy.value]
  const dd = []
  let peak = -Infinity
  s.nav_curve.forEach(p => { peak = Math.max(peak, p.nav); dd.push([p.date, p.nav / peak - 1]) })
  opt.legend = { data: ['回撤'], top: 0, right: 10, textStyle: { color: '#8b929e', fontSize: 14 } }
  opt.xAxis = { type: 'category', data: dates.value, boundaryGap: false, axisLine: { lineStyle: { color: 'rgba(232,234,237,0.2)' } }, axisLabel: { color: '#5a616d', fontSize: 13 } }
  opt.yAxis = { type: 'value', max: 0, axisLine: { show: false }, splitLine: { lineStyle: { color: 'rgba(232,234,237,0.07)' } }, axisLabel: { color: '#5a616d', fontSize: 13, formatter: v => (v * 100).toFixed(0) + '%' } }
  opt.series = [{
    name: '回撤', type: 'line', data: dd, showSymbol: false,
    lineStyle: { width: 1, color: '#ff4d4f' },
    areaStyle: { color: 'rgba(255,77,79,0.18)' },
  }]
  chart.setOption(opt, true)
  window.addEventListener('resize', () => chart.resize())
  return chart
}

const wfChartEl = ref(null)
let wfChart = null

function renderWF() {
  const wf = walkforward.value
  if (!wf || !wfChartEl.value) return
  const chart = wfChart || echarts.init(wfChartEl.value)
  wfChart = chart
  const opt = baseChartOption()
  const series = ['factor', 'cta', 'meanrev'].map(k => ({
    name: STRAT_META[k].label,
    type: 'line',
    data: wf.stitched_oos[k].nav_curve.map(p => [p.date, p.nav]),
    showSymbol: false,
    lineStyle: { width: 1.8, color: STRAT_META[k].color, type: k === 'factor' ? 'solid' : 'dashed' },
    itemStyle: { color: STRAT_META[k].color },
  }))
  opt.legend = { data: series.map(s => s.name), top: 0, right: 10, textStyle: { color: '#8b929e', fontSize: 14 }, itemWidth: 14, itemHeight: 3 }
  opt.xAxis = { type: 'category', data: wf.stitched_oos.cta.nav_curve.map(p => p.date), boundaryGap: false, axisLine: { lineStyle: { color: 'rgba(232,234,237,0.2)' } }, axisLabel: { color: '#5a616d', fontSize: 13 } }
  opt.yAxis = { type: 'value', scale: true, axisLine: { show: false }, splitLine: { lineStyle: { color: 'rgba(232,234,237,0.07)' } }, axisLabel: { color: '#5a616d', fontSize: 13, formatter: v => v.toFixed(2) } }
  opt.series = series
  chart.setOption(opt, true)
  window.addEventListener('resize', () => chart.resize())
}

let ddChart = null
let navChart = null
let factorChart = null
function onStrategyChange() { if (ddChart) renderDrawdown() }
function onScopeChange() {
  // 切换数据集后重绘三张图：用 setOption(notMerge) 清空旧序列
  setTimeout(() => {
    if (navChart) renderNav()
    if (ddChart) renderDrawdown()
    if (factorChart) renderFactor()
  }, 0)
}

function renderFactor() {
  const chart = factorChart || echarts.init(factorChartEl.value)
  factorChart = chart
  const opt = baseChartOption()
  const layers = factorResearch.value.layer_returns || []
  if (layers.length > 0) {
    // 样本池模式：因子分层收益
    opt.xAxis = { type: 'category', data: layers.map((_, i) => `L${i + 1}`), axisLine: { lineStyle: { color: 'rgba(232,234,237,0.2)' } } }
    opt.yAxis = { type: 'value', axisLine: { show: false }, splitLine: { lineStyle: { color: 'rgba(232,234,237,0.07)' } }, axisLabel: { color: '#5a616d', fontSize: 13, formatter: v => (v * 100).toFixed(1) + '%' } }
    opt.series = [{ type: 'bar', data: layers.map(v => ({ value: v, itemStyle: { color: v >= 0 ? '#ff4d4f' : '#2ecc71' } })), barWidth: '54%' }]
    opt.tooltip = { trigger: 'axis', ...opt.tooltip, formatter: p => `L${p[0].dataIndex + 1}: ${(p[0].value * 100).toFixed(2)}%` }
    opt.legend = { data: ['分层收益'], top: 0, right: 10, textStyle: { color: '#8b929e', fontSize: 14 } }
  } else {
    // 全市场模式：三策略样本内外 Sharpe 对比
    const names = Object.keys(strategies.value)
    const ins = names.map(k => strategies.value[k].oos?.in_sample_sharpe ?? strategies.value[k].metrics.sharpe)
    const outs = names.map(k => strategies.value[k].oos?.out_sample_sharpe ?? strategies.value[k].metrics.sharpe)
    opt.xAxis = { type: 'category', data: names.map(k => STRAT_META[k].label), axisLine: { lineStyle: { color: 'rgba(232,234,237,0.2)' } } }
    opt.yAxis = { type: 'value', axisLine: { show: false }, splitLine: { lineStyle: { color: 'rgba(232,234,237,0.07)' } }, axisLabel: { color: '#5a616d', fontSize: 13 } }
    opt.series = [
      { name: '样本内 Sharpe', type: 'bar', data: ins.map(v => ({ value: Number(v.toFixed(3)), itemStyle: { color: '#5eb0ef' } })), barWidth: '28%' },
      { name: '样本外 Sharpe', type: 'bar', data: outs.map(v => ({ value: Number(v.toFixed(3)), itemStyle: { color: '#f5a623' } })), barWidth: '28%' },
    ]
    opt.legend = { data: ['样本内 Sharpe', '样本外 Sharpe'], top: 0, right: 10, textStyle: { color: '#8b929e', fontSize: 14 } }
  }
  opt.grid = { left: 62, right: 18, top: 28, bottom: 28 }
  chart.setOption(opt, true)
  window.addEventListener('resize', () => chart.resize())
}

onMounted(() => {
  capitalDraft.value = String(effectiveCapital.value)  // meta 此时已声明，安全初始化输入草稿
  renderNav()
  ddChart = renderDrawdown()
  renderFactor()
  renderWF()
  loadYears()
  loadStable()
  // 入场动画改由 CSS @keyframes 自动播放，不再依赖 JS 注入 .in 类：
  // 异步/重渲染的板块（绩效卡、净值图、回撤、风险定级）此前因拿不到 .in
  // 而永久 opacity:0，表现为大片空白间隔。
})
</script>

<template>
  <main>
    <!-- 顶栏 -->
    <header class="topbar reveal d1">
      <div class="brand">
        <span class="brand-mark">◧</span>
        <span class="brand-name">QUANT<span class="accent">LAB</span></span>
        <span class="brand-sub">策略研究终端 / RESEARCH TERMINAL</span>
      </div>
      <div class="scope-switch">
        <button v-for="(item, key) in DATASETS" :key="key"
          :class="['scope-btn', { active: scope === key }]"
          @click="scope = key; onScopeChange()">{{ item.label }}</button>
      </div>
      <div class="range-control tabular">
        <span class="range-label">整体区间</span>
        <select v-model.number="startYear" :disabled="recomputing || !apiOnline" aria-label="起始年份">
          <option v-for="y in availableYears.length ? availableYears : [2018,2019,2020,2021,2022,2023,2024,2025]" :key="y" :value="y">{{ y }}</option>
        </select>
        <span class="range-arrow">→</span>
        <select v-model.number="endYear" :disabled="recomputing || !apiOnline" aria-label="结束年份">
          <option v-for="y in availableYears.length ? availableYears : [2018,2019,2020,2021,2022,2023,2024,2025]" :key="y" :value="y">{{ y }}</option>
        </select>
        <button class="recalc-btn" @click="recompute" :disabled="recomputing || !apiOnline">{{ recomputing ? '计算中…' : '重新计算' }}</button>
        <span v-if="recomputeMsg" class="recalc-msg">{{ recomputeMsg }}</span>
      </div>
      <div class="top-meta tabular">
        <span class="live-dot"></span>
        <span>{{ meta.date_start }} → {{ meta.date_end }}</span>
        <span class="sep">|</span>
        <span>数据: <b :class="meta.data_quality === 'REAL' ? 'up' : 'warn'">{{ meta.data_quality }}</b></span>
        <span class="sep">|</span>
        <span>复权: <b :class="meta.adjust_status === 'QFQ' || (meta.source_dist && Object.keys(meta.source_dist).every(k => k.includes('QFQ'))) ? 'up' : 'warn'">{{ meta.adjust_status || (meta.source_dist ? 'QFQ为主' : '—') }}</b></span>
        <span class="sep">|</span>
        <span>{{ now }}</span>
      </div>
    </header>

    <!-- 口径摘要条 -->
    <section class="specbar reveal d2" :class="{ 'is-busy': recomputing }">
      <div class="spec-item"><span class="spec-k">标的池</span><span class="spec-v">{{ meta.universe }}</span></div>
      <div class="spec-item"><span class="spec-k">{{ meta.pool ? '样本池' : '标的数' }}</span><span class="spec-v tabular">{{ meta.pool ? meta.pool.join(' · ') : (meta.n_stocks + ' 只') }}</span></div>
      <div class="spec-item capital-item" title="可直接输入初始资金（1万–1000万元），回车或移开焦点生效；与下方参数面板实时联动">
        <span class="spec-k">初始资金 <i class="cap-edit-hint">✎ 可输入</i></span>
        <span class="spec-v capital-inline">
          <span class="cap-yen">¥</span>
          <input class="capital-input tabular" type="text" inputmode="numeric"
            :value="capitalDraft"
            @focus="capitalEditing = true"
            @input="onCapitalInput($event.target.value)"
            @keyup.enter="$event.target.blur()"
            @blur="capitalEditing = false; commitCapital($event.target.value)" />
        </span>
      </div>
      <div class="spec-item"><span class="spec-k">佣金</span><span class="spec-v tabular">万{{ (meta.cost_model?.commission_rate * 10000).toFixed(1) }}/双边/最低¥{{ meta.cost_model?.commission_min }}</span></div>
      <div class="spec-item"><span class="spec-k">印花税</span><span class="spec-v tabular">万{{ (meta.cost_model?.stamp_tax_rate * 10000).toFixed(0) }}/卖出</span></div>
      <div class="spec-item"><span class="spec-k">滑点</span><span class="spec-v tabular">万{{ (meta.cost_model?.slippage_rate * 10000).toFixed(0) }}/含冲击</span></div>
      <div class="spec-item"><span class="spec-k">杠杆/做空</span><span class="spec-v">{{ meta.no_leverage ? '禁用' : '允许' }} / {{ meta.no_short ? '禁用' : '允许' }}</span></div>
    </section>

    <!-- 策略参数动态调节 -->
    <section class="panel" :class="{ 'is-busy': recomputing }">
      <div class="panel-head param-head">
        <h2>策略参数调节</h2>
        <button class="doc-toggle" @click="showParams = !showParams">{{ showParams ? '收起 ▲' : '展开参数 ▼' }}</button>
      </div>
      <div class="param-current tabular">当前生效: <b>{{ currentParamsLabel || '默认参数' }}</b></div>
      <div v-if="showParams" class="param-body">
        <div v-if="Object.keys(paramSpecs).length === 0" class="dim">参数规格未加载（计算服务未启动）</div>
        <template v-else>
          <div class="param-grid">
            <div v-for="(spec, key) in paramSpecs" :key="key" class="param-field" :title="spec.desc || ''">
              <template v-if="spec.type === 'bool'">
                <label class="param-check">
                  <input type="checkbox" v-model="editableParams[key]" />
                  <span>{{ spec.label }}<i class="param-info">?</i></span>
                </label>
                <div class="param-hint">{{ spec.desc || '开启后在训练窗内按网格选最优参数；关闭则用下方固定参数' }}</div>
              </template>
              <template v-else>
                <label class="param-label">
                  <span>{{ spec.label }}<i class="param-info">?</i></span>
                  <b v-if="key !== 'capital'" class="tabular">{{ editableParams[key] }}{{ spec.unit }}</b>
                  <b v-else class="tabular">¥{{ effectiveCapital.toLocaleString() }}</b>
                </label>
                <div v-if="key === 'capital'" class="capital-field">
                  <input class="capital-num tabular" type="text" inputmode="numeric" :value="capitalDraft"
                    @focus="capitalEditing = true"
                    @input="onCapitalInput($event.target.value)"
                    @keyup.enter="$event.target.blur()"
                    @blur="capitalEditing = false; commitCapital($event.target.value)" />
                  <span class="capital-unit">{{ spec.unit }}</span>
                </div>
                <input type="range" v-model.number="editableParams[key]"
                  :min="spec.min" :max="spec.max" :step="spec.step" class="param-range" />
              </template>
            </div>
          </div>
          <div class="param-actions">
            <button class="doc-tab" @click="loadParams" :disabled="recomputing">恢复默认</button>
            <button class="recalc-btn" @click="applyParams" :disabled="recomputing || !apiOnline">
              {{ recomputing ? '计算中…' : '应用参数并重算' }}
            </button>
          </div>
          <div class="param-note">参数改变会触发三策略与滚动窗口全部重算；缓存按参数指纹隔离，不同参数互不污染。
            为控制过拟合，训练窗选参仍只在固定网格内进行；因子方向始终由训练窗 IC 决定。</div>
        </template>
      </div>
    </section>

    <!-- 参数与结果变更对比：记住上一次，展示本次变化 -->
    <section class="panel change-panel">
      <div class="panel-head change-head">
        <h2>计算变更对比</h2>
        <div class="change-head-actions">
          <button class="doc-tab" :class="{ active: changeTab === 'diff' }" @click="changeTab = 'diff'">本次对比</button>
          <button class="doc-tab" :class="{ active: changeTab === 'history' }" @click="changeTab = 'history'">
            历史记录 <span class="tab-count">{{ calcHistory.length }}</span>
          </button>
        </div>
      </div>

      <!-- 本次对比 -->
      <template v-if="changeTab === 'diff'">
        <!-- 计算中：明确提示，不再显示上次的"结果指标无变化" -->
        <div v-if="recomputing" class="change-computing">
          <span class="busy-spinner"></span>
          <div>
            <b>正在计算…</b>
            <span class="dim">参数已提交，结果变动将在计算完成后显示</span>
            <div v-if="pendingParamChanges.length" class="pending-params">
              <span v-for="(c, i) in pendingParamChanges" :key="i" class="pending-chip">
                {{ c.label }}: {{ c.old }} <span class="accent-val">→ {{ c.new }}</span>
              </span>
            </div>
          </div>
        </div>
        <div v-else-if="!changeDiff" class="change-empty dim">
          暂无上一次记录。首次重算后会保存参数与结果快照，下次重算即可看到变化对比。
        </div>
        <template v-else>
          <div class="change-summary tabular">
            <span>上次 <b>{{ changeDiff.prevTs }}</b></span>
            <span class="sep">→</span>
            <span>本次 <b>{{ changeDiff.currTs }}</b></span>
            <span class="change-count">参数变更 <b :class="changeDiff.paramChanges.length ? 'accent-val' : ''">{{ changeDiff.paramChanges.length }}</b> 项 ·
              结果变动 <b :class="changeDiff.metricChanges.length ? 'accent-val' : ''">{{ changeDiff.metricChanges.length }}</b> 项</span>
          </div>
          <div v-if="changeDiff.rangeChanged" class="change-range">区间发生变化，结果与上次不完全可比。</div>
          <div class="change-body">
            <div class="change-col">
              <div class="doc-subhead">参数变化 / PARAMETERS</div>
              <div v-if="!changeDiff.paramChanges.length" class="dim">参数未变（仅区间或缓存变化）</div>
              <div v-for="(c, i) in changeDiff.paramChanges" :key="i" class="change-row">
                <span class="change-name">{{ c.label }}</span>
                <span class="change-old tabular">{{ c.old }}</span>
                <span class="change-arrow">→</span>
                <span class="change-new tabular">{{ c.new }}</span>
              </div>
            </div>
            <div class="change-col">
              <div class="doc-subhead">结果变动 / RESULTS</div>
              <div v-if="!metricGroups.length" class="dim">结果指标无变化</div>
              <div v-for="g in metricGroups" :key="g.key" class="metric-group">
                <div class="metric-group-head">
                  <span class="metric-group-title">{{ g.label }}</span>
                  <span class="metric-group-count">{{ g.items.length }} 项</span>
                </div>
                <div v-for="(c, i) in g.items" :key="i" class="change-row">
                  <span class="change-name">{{ c.label }}</span>
                  <span class="change-old tabular">{{ c.old }}</span>
                  <span class="change-arrow">→</span>
                  <span class="change-new tabular" :class="c.rising ? 'up' : 'down'">
                    {{ c.new }} <small>({{ c.rising ? '↑' : '↓' }}{{ c.delta }})</small>
                  </span>
                </div>
              </div>
            </div>
          </div>
        </template>
      </template>

      <!-- 历史记录 -->
      <template v-else>
        <div class="history-toolbar">
          <span class="dim">共 {{ calcHistory.length }} 条 · 最多保留 30 条（新→旧）</span>
          <button class="doc-tab danger" @click="wipeHistory" :disabled="!calcHistory.length">清空全部</button>
        </div>
        <div v-if="!calcHistory.length" class="change-empty dim">暂无计算记录。每次重算后会自动保存参数与结果。</div>
        <div v-else class="history-list">
          <div v-for="(h, i) in calcHistory" :key="h.snapshot?.id || i" class="history-item"
               :class="{ 'is-open': expandedHistoryId === h.snapshot?.id }">
            <div class="history-row">
              <button class="history-toggle" @click="toggleHistoryDetail(h.snapshot?.id)"
                      :aria-expanded="expandedHistoryId === h.snapshot?.id" title="点击展开/收起详情">
                <span class="history-idx">#{{ calcHistory.length - i }}</span>
                <b class="history-ts tabular">{{ h.snapshot?.ts }}</b>
                <span class="history-range tabular">{{ h.snapshot?.range?.start }}–{{ h.snapshot?.range?.end }}</span>
                <span class="history-chevron">{{ expandedHistoryId === h.snapshot?.id ? '▾' : '▸' }}</span>
              </button>
              <button class="history-del" @click="deleteHistory(h.snapshot?.id)" title="删除这条记录">✕</button>
            </div>
            <div class="history-label">{{ h.snapshot?.paramsLabel || '自定义参数' }}</div>
            <div class="history-stats tabular">
              <span v-for="(s, key) in (h.snapshot?.strategies || {})" :key="key">
                {{ STRAT_META[key]?.label || key }} <b :class="s.annual_return >= 0 ? 'up' : 'down'">{{ pct(s.annual_return) }}</b>
              </span>
            </div>
            <div v-if="h.diff" class="history-diff">
              参数变更 <b :class="h.diff.paramChanges.length ? 'accent-val' : ''">{{ h.diff.paramChanges.length }}</b> 项 ·
              结果变动 <b :class="h.diff.metricChanges.length ? 'accent-val' : ''">{{ h.diff.metricChanges.length }}</b> 项
              <span v-if="h.diff.rangeChanged" class="dim"> · 区间变化</span>
            </div>
            <div v-else class="history-diff dim">首次记录（无对比基线）</div>

            <div v-if="expandedHistoryId === h.snapshot?.id" class="history-detail">
              <div class="history-detail-grid">
                <div class="history-detail-col">
                  <div class="doc-subhead">本次参数 / PARAMETERS</div>
                  <div v-for="p in historyParams(h)" :key="p.key" class="history-param-row">
                    <span>{{ p.label }}</span><b class="tabular">{{ p.value }}</b>
                  </div>
                  <div class="history-meta-line tabular">
                    {{ h.snapshot?.range?.scope === 'universe' ? '全市场' : '样本池' }} ·
                    {{ h.snapshot?.folds }} 折滚动 ·
                    缓存 {{ h.snapshot?.cacheHit || '无' }}
                  </div>
                </div>
                <div class="history-detail-col">
                  <div class="doc-subhead">本次指标 / SNAPSHOT</div>
                  <div v-for="(s, key) in (h.snapshot?.strategies || {})" :key="key" class="history-metric-set">
                    <div class="history-metric-title">{{ STRAT_META[key]?.label || key }}</div>
                    <div class="history-param-row"><span>年化收益</span><b class="tabular" :class="s.annual_return >= 0 ? 'up' : 'down'">{{ pct(s.annual_return) }}</b></div>
                    <div class="history-param-row"><span>累计收益</span><b class="tabular" :class="s.total_return >= 0 ? 'up' : 'down'">{{ pct(s.total_return) }}</b></div>
                    <div class="history-param-row"><span>Sharpe</span><b class="tabular">{{ num(s.sharpe) }}</b></div>
                    <div class="history-param-row"><span>最大回撤</span><b class="tabular">{{ pct(s.max_drawdown) }}</b></div>
                    <div class="history-param-row"><span>样本外 Sharpe</span><b class="tabular">{{ num(s.oos?.out_sample_sharpe) }}</b></div>
                  </div>
                  <div class="doc-subhead history-diff-head">相对上次变动 / CHANGES</div>
                  <template v-if="h.diff">
                    <div v-if="h.diff.paramChanges.length" class="history-compact">
                      <span v-for="(c, ci) in h.diff.paramChanges" :key="ci" class="pending-chip">
                        {{ c.label }}: {{ c.old }} → {{ c.new }}
                      </span>
                    </div>
                    <div v-if="!historyMetricGroups(h).length" class="dim">结果指标无变化</div>
                    <div v-for="g in historyMetricGroups(h)" :key="g.key" class="metric-group">
                      <div class="metric-group-head">
                        <span class="metric-group-title">{{ g.label }}</span>
                        <span class="metric-group-count">{{ g.items.length }} 项</span>
                      </div>
                      <div v-for="(c, ci) in g.items" :key="ci" class="change-row">
                        <span class="change-name">{{ c.label }}</span>
                        <span class="change-old tabular">{{ c.old }}</span>
                        <span class="change-arrow">→</span>
                        <span class="change-new tabular" :class="c.rising ? 'up' : 'down'">
                          {{ c.new }} <small>({{ c.rising ? '↑' : '↓' }}{{ c.delta }})</small>
                        </span>
                      </div>
                    </div>
                  </template>
                  <div v-else class="dim">首次记录（无对比基线）</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </template>
    </section>

    <!-- 研究数据样本说明 -->
    <section v-if="sampleNote" class="panel" :class="{ 'is-busy': recomputing }">
      <div class="panel-head sample-head">
        <h2>研究数据样本说明</h2>
        <button class="doc-toggle" @click="showSample = !showSample">{{ showSample ? '收起 ▲' : '展开详情 ▼' }}</button>
      </div>
      <div class="sample-brief">
        <span class="tabular">候选 {{ sampleNote.universe.candidate_count }} 只 → 清洗后 {{ sampleNote.universe.cleaned_count }} 只 → 本次选中 <b class="accent-val">{{ sampleNote.universe.selected_count }} 只</b></span>
        <span class="tabular">{{ sampleNote.period.selected_start }} → {{ sampleNote.period.selected_end }}</span>
        <span class="tabular">前复权 {{ sampleNote.data_source.em_qfq_count }} / 未复权 {{ sampleNote.data_source.sina_unadjusted_count }} / 失败 {{ sampleNote.data_source.failed_count }}</span>
      </div>
      <div v-if="showSample" class="sample-body">
        <div class="sample-grid">
          <div>
            <div class="doc-subhead">标的池与清洗 / UNIVERSE</div>
            <div class="sample-line"><span>市场</span><b>{{ sampleNote.universe.market }}</b></div>
            <div v-for="(r, i) in sampleNote.universe.clean_rules" :key="i" class="sample-rule">· {{ r }}</div>
            <div class="doc-subhead" style="margin-top:16px">数据区间 / PERIOD</div>
            <div class="sample-line"><span>区间</span><b class="tabular">{{ sampleNote.period.config_start }} → {{ sampleNote.period.config_end }}</b></div>
            <div class="sample-line"><span>频率</span><b>{{ sampleNote.period.frequency === 'daily' ? '日频' : sampleNote.period.frequency }}</b></div>
            <div class="sample-line"><span>滚动</span><b>{{ sampleNote.period.rolling.train_years }}年训练 + {{ sampleNote.period.rolling.test_years }}年样本外，步进{{ sampleNote.period.rolling.step_years }}年</b></div>
          </div>
          <div>
            <div class="doc-subhead">数据源分布 / SOURCES</div>
            <div class="sample-line"><span>东财前复权</span><b class="tabular">{{ sampleNote.data_source.em_qfq_count }} 只</b></div>
            <div class="sample-line"><span>新浪未复权</span><b class="tabular">{{ sampleNote.data_source.sina_unadjusted_count }} 只</b></div>
            <div class="sample-line"><span>拉取失败</span><b class="tabular">{{ sampleNote.data_source.failed_count }} 只</b></div>
            <div class="doc-note" style="margin-top:8px">{{ sampleNote.data_source.adjust_note }}</div>
            <div class="doc-subhead" style="margin-top:16px">成本口径 / COST</div>
            <div class="sample-line"><span>佣金</span><b>{{ sampleNote.cost_assumption.commission }}</b></div>
            <div class="sample-line"><span>印花税</span><b>{{ sampleNote.cost_assumption.stamp_tax }}</b></div>
            <div class="sample-line"><span>滑点</span><b>{{ sampleNote.cost_assumption.slippage }}</b></div>
            <div class="sample-line"><span>杠杆 / 做空</span><b>{{ sampleNote.cost_assumption.leverage }} / {{ sampleNote.cost_assumption.short }}</b></div>
          </div>
        </div>
        <!-- 标的池筛选漏斗：原本池组成 + 逐层筛除，全部来自真实统计 -->
        <template v-if="sampleNote.universe.funnel">
          <div class="doc-subhead funnel-head">标的池筛选漏斗 / UNIVERSE FUNNEL</div>
          <div class="funnel-wrap">
            <div class="funnel-grid">
              <div class="funnel-stage">
                <span class="funnel-k">原始扫描（{{ sampleNote.universe.funnel.snapshot.source }}）</span>
                <b class="funnel-v tabular">{{ sampleNote.universe.funnel.snapshot.raw_total }}</b>
                <span class="funnel-sub">全市场快照</span>
              </div>
              <div class="funnel-arrow">→</div>
              <div class="funnel-stage">
                <span class="funnel-k">清洗后</span>
                <b class="funnel-v tabular">{{ sampleNote.universe.funnel.pool.count }}</b>
                <span class="funnel-sub">建池清单</span>
              </div>
              <div class="funnel-arrow">→</div>
              <div class="funnel-stage">
                <span class="funnel-k">取数成功</span>
                <b class="funnel-v tabular">{{ sampleNote.universe.funnel.pipeline.fetch_ok }}</b>
                <span class="funnel-sub">有历史行情</span>
              </div>
              <div class="funnel-arrow">→</div>
              <div class="funnel-stage highlight">
                <span class="funnel-k">实际入回测</span>
                <b class="funnel-v tabular">{{ sampleNote.universe.funnel.pipeline.in_backtest }}</b>
                <span class="funnel-sub">面板标的数</span>
              </div>
            </div>
            <div class="funnel-detail">
              <div class="funnel-line"><span>筛除 ST / *ST</span><b class="tabular">−{{ sampleNote.universe.funnel.snapshot.excluded_st }}</b></div>
              <div class="funnel-line"><span>筛除退市标记</span><b class="tabular">−{{ sampleNote.universe.funnel.snapshot.excluded_delisted_mark }}</b></div>
              <div class="funnel-line"><span>筛除非沪深代码（北交所 4/8/9 等）</span><b class="tabular">−{{ sampleNote.universe.funnel.snapshot.excluded_non_sh_sz_code }}</b></div>
              <div class="funnel-line"><span>行情拉取失败（无数据源）</span><b class="tabular">−{{ sampleNote.universe.funnel.pipeline.fetch_failed }}</b></div>
              <div class="funnel-line"><span>历史数据不足 100 日（次新股）</span><b class="tabular">−{{ sampleNote.universe.funnel.pipeline.dropped_short_history }}</b></div>
            </div>
          </div>
          <div class="doc-subhead" style="margin-top:16px">原本池组成 / POOL COMPOSITION</div>
          <div class="composition-grid">
            <div v-for="(cnt, name) in sampleNote.universe.funnel.pool.boards" :key="name" class="composition-item">
              <span>{{ name }}</span><b class="tabular">{{ cnt }}</b>
            </div>
          </div>
          <div class="doc-note" style="margin-top:10px">{{ sampleNote.universe.funnel.note }}</div>
        </template>
        <div class="doc-subhead" style="margin-top:18px">局限与偏差 / CAVEATS</div>
        <div v-for="(c, i) in sampleNote.caveats" :key="i" class="sample-caveat">⚑ {{ c }}</div>
        <div class="sample-compliance">{{ sampleNote.compliance }}</div>
      </div>
    </section>

    <!-- 质量门告警 -->
    <div class="gate-banner reveal d2" :class="qualityGate.verdict === '不放行' ? 'gate-block' : 'gate-cond'">
      <span class="gate-icon">⚑</span>
      <div><b>质量门裁决：{{ qualityGate.verdict }}</b><span v-if="qualityGate.issues.length" class="gate-issues"> — {{ qualityGate.issues.join('；') }}</span></div>
    </div>

    <!-- 绩效指标卡 -->
    <section class="cards reveal d3" :class="{ 'is-busy': recomputing }">
      <div v-for="(s, key) in strategies" :key="key" class="card" :style="{ '--card-color': STRAT_META[key].color }">
        <div class="card-top"><span class="card-en">{{ STRAT_META[key].en }}</span><span class="card-label">{{ STRAT_META[key].label }}</span></div>
        <div class="card-hero tabular" :class="s.metrics.annual_return >= 0 ? 'up' : 'down'">{{ pct(s.metrics.annual_return) }}</div>
        <div class="card-hero-cap">年化收益 / ANNUAL RETURN</div>
        <div class="card-grid tabular">
          <div><span>累计</span><b :class="s.metrics.total_return >= 0 ? 'up' : 'down'">{{ pct(s.metrics.total_return) }}</b></div>
          <div><span>Sharpe</span><b>{{ num(s.metrics.sharpe) }}</b></div>
          <div><span>最大回撤</span><b class="down">{{ pct(s.metrics.max_drawdown) }}</b></div>
          <div><span>Calmar</span><b>{{ num(s.metrics.calmar) }}</b></div>
          <div><span>年化波动</span><b>{{ pct(s.metrics.annual_vol) }}</b></div>
          <div><span>交易笔数</span><b>{{ s.trade_count }}</b></div>
          <div><span>胜率</span><b :title="s.trade_metrics_applicable === false ? '连续持仓+周期调仓，无离散买卖交易，交易级指标不适用' : ''">{{ s.trade_metrics_applicable === false ? '—' : pct(s.metrics.win_rate) }}</b></div>
          <div><span>盈亏比</span><b :title="s.trade_metrics_applicable === false ? '连续持仓+周期调仓，无离散买卖交易，交易级指标不适用' : ''">{{ s.trade_metrics_applicable === false ? '—' : num(s.metrics.profit_factor, 2) }}</b></div>
          <div><span>期望收益</span><b :class="s.metrics.expectancy >= 0 ? 'up' : 'down'" :title="s.trade_metrics_applicable === false ? '连续持仓+周期调仓，无离散买卖交易，交易级指标不适用' : ''">{{ s.trade_metrics_applicable === false ? '—' : pct(s.metrics.expectancy) }}</b></div>
        </div>
      </div>
    </section>

    <!-- 净值对比图 -->
    <section class="panel reveal d4" :class="{ 'is-busy': recomputing }">
      <div class="panel-head"><h2>策略净值对比</h2><span class="panel-sub">NORMALIZED NAV · 基准 1.00</span></div>
      <div ref="navChartEl" class="chart chart-lg"></div>
    </section>

    <!-- 滚动窗口 walk-forward -->
    <section v-if="walkforward" class="panel" :class="{ 'is-busy': recomputing }">
      <div class="panel-head"><h2>滚动窗口检验</h2><span class="panel-sub">WALK-FORWARD · 3Y TRAIN → 1Y OOS · ROLL 1Y</span></div>
      <div class="wf-method">{{ walkforward.method }}</div>
      <div class="wf-grid">
        <div class="wf-chart-wrap">
          <div class="doc-subhead">样本外拼接净值 / STITCHED OOS NAV</div>
          <div ref="wfChartEl" class="chart chart-sm"></div>
        </div>
        <div class="wf-table-wrap">
          <div class="doc-subhead">各折明细 / FOLDS</div>
          <table class="wf-table tabular">
            <thead><tr><th>训练→测试</th><th>CTA参数</th><th>CTA OOS</th><th>因子 OOS</th><th>回归 OOS</th></tr></thead>
            <tbody>
              <tr v-for="(f, i) in walkforward.folds" :key="i">
                <td>{{ f.train[0] }}–{{ f.train[2] }} → {{ f.test[0] }}</td>
                <td>{{ f.cta.params }}</td>
                <td :class="f.cta.oos_sharpe >= 0 ? 'up' : 'down'">{{ num(f.cta.oos_sharpe, 2) }}</td>
                <td :class="f.factor.oos_sharpe >= 0 ? 'up' : 'down'">{{ num(f.factor.oos_sharpe, 2) }}</td>
                <td :class="f.meanrev.oos_sharpe >= 0 ? 'up' : 'down'">{{ num(f.meanrev.oos_sharpe, 2) }}</td>
              </tr>
            </tbody>
          </table>
          <div class="wf-summary tabular">
            <span>拼接OOS年化: <b :class="walkforward.stitched_oos.cta.metrics.annual_return>=0?'up':'down'">{{ pct(walkforward.stitched_oos.cta.metrics.annual_return) }}</b>(CTA)</span>
            <span>Sharpe: <b>{{ num(walkforward.stitched_oos.cta.metrics.sharpe, 2) }}</b></span>
            <span>折数: <b>{{ walkforward.folds.length }}</b></span>
          </div>
        </div>
      </div>
    </section>

    <!-- 策略实现详情 -->
    <section class="panel reveal d4">
      <div class="panel-head doc-head">
        <h2>策略实现详情</h2>
        <button class="doc-toggle" @click="showDocs = !showDocs">{{ showDocs ? '收起 ▲' : '展开计算逻辑 ▼' }}</button>
      </div>
      <div v-if="showDocs" class="doc-body">
        <div class="doc-tabs">
          <button v-for="(doc, key) in STRATEGY_DOCS" :key="key"
            :class="['doc-tab', { active: activeDoc === key }]"
            @click="activeDoc = key">{{ doc.label }}</button>
        </div>
        <div class="doc-intro">
          <span class="doc-en">{{ currentDoc.en }}</span>
          <p class="doc-tagline">{{ currentDoc.tagline }}</p>
          <span class="doc-universe-tabular tabular">{{ docSteps.universe }}</span>
        </div>
        <div class="doc-grid">
          <div class="doc-steps">
            <div class="doc-subhead">计算步骤 / COMPUTATION</div>
            <div v-for="step in docSteps.steps" :key="step.n" class="doc-step">
              <span class="step-num tabular">{{ String(step.n).padStart(2, '0') }}</span>
              <div class="step-content">
                <div class="step-title">{{ step.title }}</div>
                <div class="step-body tabular">{{ step.body }}</div>
              </div>
            </div>
          </div>
          <div class="doc-side">
            <div class="doc-subhead">关键参数 / PARAMETERS</div>
            <table class="param-table">
              <tbody>
                <tr v-for="(val, key) in currentDoc.params" :key="key"><td>{{ key }}</td><td class="tabular">{{ val }}</td></tr>
              </tbody>
            </table>
            <div class="doc-subhead" style="margin-top:18px">成本口径 / COST</div>
            <div class="doc-note">{{ currentDoc.cost }}</div>
            <div class="doc-subhead" style="margin-top:18px">防未来函数 / NO LOOKAHEAD</div>
            <div class="doc-note">{{ currentDoc.nolookahead }}</div>
          </div>
        </div>
      </div>
      <div v-else class="doc-collapsed-hint">点击展开查看每个策略的计算公式、参数与成本口径</div>
    </section>

    <!-- 稳定盈利策略研究 -->
    <section v-if="stableReport" class="panel stable-panel reveal d4">
      <div class="panel-head doc-head">
        <h2>稳定盈利策略研究</h2>
        <span class="panel-sub">STABLE PROFIT · 5 CANDIDATES · OOS</span>
      </div>
      <div class="stable-verdict" :class="stableReport.final_verdict === '放行' ? 'up' : 'down'">
        <b>质量门：{{ stableReport.final_verdict }}</b>
        <span>{{ stableReport.note }}</span>
      </div>
      <div class="doc-tabs">
        <button :class="['doc-tab', { active: stableTab === 'candidates' }]" @click="stableTab = 'candidates'">候选赛马</button>
        <button :class="['doc-tab', { active: stableTab === 'gate' }]" @click="stableTab = 'gate'">验收门槛</button>
        <button :class="['doc-tab', { active: stableTab === 'gaps' }]" @click="stableTab = 'gaps'">数据缺口</button>
      </div>

      <div v-if="stableTab === 'candidates'" class="stable-table-wrap">
        <table class="wf-table stable-table tabular">
          <thead>
            <tr>
              <th>候选</th><th>Calmar</th><th>Sharpe</th><th>最大回撤</th>
              <th>期望/笔</th><th>95%CI下界</th><th>笔数</th>
              <th>成本×2期望</th><th>Deflated z</th><th>判定</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="c in stableReport.candidates" :key="c.key">
              <td class="stable-name"><b>{{ c.key }} {{ c.name }}</b><span class="dim"> {{ c.en }}</span></td>
              <td :class="c.calmar >= stableReport.thresholds.calmar ? 'up' : 'down'">{{ num(c.calmar, 3) }}</td>
              <td :class="c.sharpe >= stableReport.thresholds.sharpe ? 'up' : 'down'">{{ num(c.sharpe, 3) }}</td>
              <td class="down">{{ pct(c.max_drawdown) }}</td>
              <td :class="c.expectancy > 0 ? 'up' : 'down'">{{ pct(c.expectancy) }}</td>
              <td :class="c.ci_low > 0 ? 'up' : 'down'">{{ pct(c.ci_low) }}</td>
              <td>{{ c.n_trades }}</td>
              <td :class="c.cost_x2.expectancy > 0 ? 'up' : 'down'">{{ pct(c.cost_x2.expectancy) }}</td>
              <td>{{ num(c.deflated_z, 2) }}</td>
              <td><span class="verdict-chip" :class="verdictClass(c.verdict)">{{ c.verdict }}</span></td>
            </tr>
          </tbody>
        </table>
        <div class="stable-reasons">
          <div v-for="c in stableReport.candidates" :key="c.key" class="stable-reason">
            <b>{{ c.key }}</b><span>{{ c.reasons.join('；') || '全部硬门槛通过' }}</span>
          </div>
        </div>
      </div>

      <div v-else-if="stableTab === 'gate'" class="stable-grid2">
        <div>
          <div class="doc-subhead">硬门槛 / HARD GATES</div>
          <table class="param-table stable-thresholds">
            <tbody>
              <tr v-for="(v, k) in stableReport.thresholds" :key="k">
                <td>{{ k }}</td><td class="tabular">{{ v }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div>
          <div class="doc-subhead">过拟合四件套 / ROBUSTNESS</div>
          <div class="stable-four">
            <div v-for="c in stableReport.candidates" :key="c.key" class="stable-four-row">
              <b>{{ c.key }}</b>
              <span v-for="(pass, name) in c.four_checks" :key="name"
                :class="pass === true ? 'up' : (pass === false ? 'down' : 'dim')">
                {{ fourLabel(name) }}:{{ pass === true ? '过' : (pass === false ? '未过' : '未做') }}
              </span>
            </div>
          </div>
        </div>
      </div>

      <div v-else class="stable-gaps">
        <div v-for="g in stableReport.gaps" :key="g.item" class="stable-gap">
          <b>{{ g.item }}</b>
          <span class="stable-gap-status" :class="g.status === 'ok' ? 'up' : 'down'">{{ g.status }}</span>
          <span>{{ g.detail }}</span>
        </div>
      </div>
    </section>

    <!-- 回撤 + 因子分层 -->
    <section class="panel-row reveal d4" :class="{ 'is-busy': recomputing }">
      <div class="panel">
        <div class="panel-head">
          <h2>回撤曲线</h2>
          <div class="strat-tabs">
            <button v-for="(m, key) in STRAT_META" :key="key"
              :class="['tab', { active: activeStrategy === key }]"
              @click="activeStrategy = key; onStrategyChange()">{{ m.label }}</button>
          </div>
        </div>
        <div ref="ddChartEl" class="chart chart-sm"></div>
      </div>
      <div class="panel">
        <div class="panel-head"><h2>{{ factorResearch.layer_returns?.length ? '因子分层收益' : '样本内外稳健性' }}</h2><span class="panel-sub">{{ factorResearch.layer_returns?.length ? 'QUINTILE SPREAD' : 'IN/OUT SAMPLE SHARPE' }}</span></div>
        <div ref="factorChartEl" class="chart chart-sm"></div>
        <div v-if="factorResearch.layer_returns?.length" class="factor-readout tabular">
          <div><span>IC</span><b>{{ num(factorResearch.ic) }}</b></div>
          <div><span>ICIR</span><b>{{ num(factorResearch.icir) }}</b></div>
          <div><span>IC(校正)</span><b>{{ num(factorResearch.ic_corrected?.momentum) }}</b></div>
        </div>
        <div v-else class="factor-readout tabular">
          <div><span>DSR(因子)</span><b>{{ num(strategies.factor?.deflated_sharpe) }}</b></div>
          <div><span>DSR(CTA)</span><b>{{ num(strategies.cta?.deflated_sharpe) }}</b></div>
        </div>
      </div>
    </section>

    <!-- 风险定级 -->
    <section class="panel reveal d5" :class="{ 'is-busy': recomputing }">
      <div class="panel-head"><h2>风险定级与契约</h2><span class="panel-sub">IF_RISK LEDGER</span></div>
      <table class="ledger">
        <thead><tr><th>要素</th><th>裁决</th><th>IF_RISK 具体动作</th></tr></thead>
        <tbody>
          <tr v-for="(e, i) in riskElements" :key="i">
            <td>{{ e.name }}</td>
            <td><span :class="['badge', e.verdict === 'PASS' ? 'badge-pass' : 'badge-warn']">{{ e.verdict }}</span></td>
            <td class="dim">{{ e.if_risk }}</td>
          </tr>
        </tbody>
      </table>
    </section>

    <!-- 按策略选股 -->
    <section class="panel">
      <div class="panel-head picker-head">
        <h2>按策略选股</h2>
        <div class="picker-controls">
          <label>Top
            <select v-model.number="picksTopn" :disabled="picksLoading || !apiOnline" aria-label="选股数量">
              <option :value="10">10</option><option :value="20">20</option>
              <option :value="30">30</option><option :value="50">50</option>
            </select>
          </label>
          <button class="recalc-btn" @click="loadPicks" :disabled="picksLoading || !apiOnline">{{ picksLoading ? '计算中…' : '生成信号' }}</button>
        </div>
      </div>
      <div class="picker-compliance">⚑ {{ picksData?.compliance || '仅为策略信号研究输出，不构成投资建议、不是买卖点、不承诺收益' }}</div>
      <div v-if="picksMsg" class="picker-msg">{{ picksMsg }}</div>
      <div v-if="picksData" class="picker-body">
        <div class="doc-tabs">
          <button v-for="(label, key) in { factor: '多因子选股', cta: 'CTA 趋势', meanrev: '均值回归' }" :key="key"
            :class="['doc-tab', { active: picksStrategy === key }]"
            @click="picksStrategy = key">{{ label }}</button>
        </div>
        <div v-if="picksData.strategies[picksStrategy]?.error" class="picker-msg">{{ picksData.strategies[picksStrategy].error }}</div>
        <template v-else-if="picksData.strategies[picksStrategy]">
          <div class="picker-meta tabular">
            <span>规则: <b>{{ picksData.strategies[picksStrategy].params || (picksData.strategies[picksStrategy].active_factors?.join('+') || '训练窗定因子方向') }}</b></span>
            <span v-if="picksData.strategies[picksStrategy].n_signals !== undefined">全市场信号数: <b>{{ picksData.strategies[picksStrategy].n_signals }}</b></span>
            <span v-if="picksData.strategies[picksStrategy].ics">训练窗IC: <b>{{ JSON.stringify(picksData.strategies[picksStrategy].ics) }}</b></span>
          </div>
          <table class="picker-table tabular">
            <thead><tr>
              <th>#</th><th>代码</th><th>名称</th>
              <th v-if="picksStrategy === 'factor'">综合得分</th>
              <th v-if="picksStrategy === 'factor'">反转Z</th>
              <th v-if="picksStrategy === 'factor'">低波Z</th>
              <th v-if="picksStrategy === 'factor'">动量Z</th>
              <th v-if="picksStrategy === 'cta'">60日动量</th>
              <th v-if="picksStrategy === 'cta'">MA20/MA60</th>
              <th v-if="picksStrategy === 'meanrev'">Z-Score</th>
              <th v-if="picksStrategy === 'meanrev'">现价/MA20</th>
            </tr></thead>
            <tbody>
              <tr v-for="(p, i) in picksData.strategies[picksStrategy].picks" :key="p.symbol">
                <td class="dim">{{ String(i + 1).padStart(2, '0') }}</td>
                <td>{{ p.symbol }}</td>
                <td>{{ p.name || '—' }}</td>
                <template v-if="picksStrategy === 'factor'">
                  <td class="accent-val">{{ p.score }}</td><td>{{ p.reversal_z }}</td>
                  <td>{{ p.lowvol_z }}</td><td>{{ p.momentum_z }}</td>
                </template>
                <template v-else-if="picksStrategy === 'cta'">
                  <td class="accent-val">{{ pct(p.momentum_60d) }}</td>
                  <td>{{ p.ma20 }} / {{ p.ma60 }}</td>
                </template>
                <template v-else>
                  <td class="accent-val">{{ p.zscore }}</td>
                  <td>{{ p.close }} / {{ p.ma20 }}</td>
                </template>
              </tr>
            </tbody>
          </table>
          <div v-if="!picksData.strategies[picksStrategy].picks?.length" class="dim" style="padding:16px 0">该策略在当前截面无信号（空仓）</div>
        </template>
        <div v-else class="dim" style="padding:16px 0">点击"生成信号"查看最新截面的策略选股结果</div>
      </div>
    </section>

    <!-- 页脚合规 -->
    <footer class="footer reveal d5">
      <span>投资有风险，本内容仅供研究与教育，不构成投资建议。回测结果不等于实盘表现，历史业绩不代表未来。不荐股、不给买卖点与目标价、不承诺收益。</span>
      <span class="tabular">QuantLab v0.1.0 · RESEARCH ONLY · 红涨绿跌</span>
    </footer>
  </main>
</template>

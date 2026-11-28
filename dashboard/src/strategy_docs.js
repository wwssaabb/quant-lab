// 策略实现详情：内容逐条对应真实代码
// 全市场: scripts/run_universe_backtest.py
// 样本池: quantlab/strategies/{factor,cta,meanrev}.py + scripts/generate_dashboard_data.py

export const STRATEGY_DOCS = {
  factor: {
    label: '多因子选股',
    en: 'MULTI-FACTOR CROSS-SECTION',
    tagline: '三因子横截面打分，等权持有得分最高的 50 只',
    modes: {
      universe: {
        universe: '全市场 4945 只（东财前复权）',
        steps: [
          { n: 1, title: '构造三个因子', body: '全部 shift(1) 只用 t-1 及之前数据：短期反转 = −过去20日收益之和；低波动 = −过去60日收益标准差；中期动量 = 过去120日收益之和' },
          { n: 2, title: '横截面标准化', body: '每个因子按当日全市场做 z-score：(x − 当日横截面均值) / 当日横截面标准差' },
          { n: 3, title: '等权合成得分', body: 'score = (z反转 + z低波 + z动量) / 3' },
          { n: 4, title: '选股与调仓', body: '每 5 个交易日调仓一次，取 score 排名前 50 只，等权持有；换手率 = 换出标的数 / 持仓数' },
          { n: 5, title: '扣除成本', body: '调仓日成本 = 换手率 × (买入佣金+滑点 + 卖出佣金+印花税+滑点)，与 config/params.json 口径一致' },
        ],
      },
      sample: {
        universe: '样本池 5 只（等权组合）',
        steps: [
          { n: 1, title: '构造动量因子', body: 'momentum = 过去 20 日收益率 = close / close.shift(20) − 1' },
          { n: 2, title: '生成仓位', body: 'position = 1 当 momentum > 0，否则 0（仅做多，无杠杆无做空）' },
          { n: 3, title: '因子有效性检验', body: 'Spearman IC = rank(因子) 与 rank(未来1日收益) 的相关系数；ICIR = 滚动 60 日 IC 均值 / 标准差；Bonferroni 多重检验校正' },
          { n: 4, title: '五分层回测', body: '按复合因子横截面分 5 层，各层等权持有下一期，观察收益单调性' },
        ],
      },
    },
    params: [['反转窗口', '20 日'], ['低波动窗口', '60 日'], ['动量窗口', '120 日'], ['持仓数 TopN', '50 只'], ['调仓周期', '5 日'], ['杠杆 / 做空', '禁用']],
    cost: '佣金万2.5双边(最低¥5) + 印花税万5仅卖出 + 滑点万2(含冲击)',
    nolookahead: '三因子全部 shift(1)，信号收盘后计算、下一期生效；数据层 check_no_lookahead() 自检拦截未来价格引用。',
  },
  cta: {
    label: 'CTA 趋势',
    en: 'DUAL MA + MOMENTUM FILTER',
    tagline: '双均线确认趋势 + 动量过滤，趋势向上满仓、否则空仓',
    modes: {
      universe: {
        universe: '标的 = 全市场等权组合净值',
        steps: [
          { n: 1, title: '构造标的净值', body: '全市场逐日等权收益 rets，极端值裁截至 ±11%；净值 = cumprod(1 + 等权收益)' },
          { n: 2, title: '计算双均线', body: 'MA_fast = close 的 20 日滚动均值；MA_slow = close 的 60 日滚动均值' },
          { n: 3, title: '动量确认', body: 'mom = close.pct_change(60)，即过去 60 日收益率' },
          { n: 4, title: '生成信号', body: 'signal = 1 当 (MA_fast > MA_slow) 且 (mom > 0)，否则 0；position = signal（0/1）' },
          { n: 5, title: '扣除成本', body: '仓位 0→1：扣 佣金+滑点；1→0：扣 佣金+印花税+滑点' },
        ],
      },
      sample: {
        universe: '标的 = 样本池 5 只等权组合净值',
        steps: [
          { n: 1, title: '计算双均线', body: 'MA_fast = close 的 20 日滚动均值；MA_slow = close 的 60 日滚动均值' },
          { n: 2, title: '动量确认', body: 'mom = close.pct_change(60)' },
          { n: 3, title: '生成信号', body: 'signal = 1 当 (MA_fast > MA_slow) 且 (mom > 0)，否则 0；position = signal' },
          { n: 4, title: '扣除成本', body: '买入扣 佣金+滑点；卖出扣 佣金+印花税+滑点（事件驱动引擎逐笔核算）' },
        ],
      },
    },
    params: [['快线 MA', '20 日'], ['慢线 MA', '60 日'], ['动量确认', '60 日'], ['仓位', '0 / 1'], ['杠杆 / 做空', '禁用']],
    cost: '佣金万2.5双边(最低¥5) + 印花税万5仅卖出 + 滑点万2(含冲击)',
    nolookahead: '均线只取当期及之前的滚动窗口，无 shift(-k) 未来引用；信号当日收盘确认、下一日生效。',
  },
  meanrev: {
    label: '均值回归',
    en: 'BOLLINGER Z-SCORE REVERSAL',
    tagline: '价格跌破均值 2 个标准差入场，回归均值时离场',
    modes: {
      universe: {
        universe: '标的 = 全市场等权组合净值',
        steps: [
          { n: 1, title: '构造标的净值', body: '同 CTA：全市场逐日等权收益（±11% 裁截）累积成净值' },
          { n: 2, title: '计算布林带', body: 'MA20 = close 的 20 日滚动均值；STD20 = close 的 20 日滚动标准差（为 0 时 Z 置空）' },
          { n: 3, title: '计算 Z-Score', body: 'Z = (close − MA20) / STD20' },
          { n: 4, title: '状态机交易', body: '空仓时 Z ≤ −2 入场(position=1)；持仓时 Z ≥ 0 离场(position=0)；其余保持原状态' },
          { n: 5, title: '扣除成本', body: '仓位切换时按方向扣 佣金+滑点（买）/ 佣金+印花税+滑点（卖）' },
        ],
      },
      sample: {
        universe: '标的 = 样本池 5 只等权组合净值',
        steps: [
          { n: 1, title: '计算布林带', body: 'MA20 = 20 日滚动均值；STD20 = 20 日滚动标准差' },
          { n: 2, title: '计算 Z-Score', body: 'Z = (close − MA20) / STD20' },
          { n: 3, title: '状态机交易', body: '空仓时 Z ≤ −2 入场；持仓时 Z ≥ 0 离场；仅做多' },
          { n: 4, title: '扣除成本', body: '事件驱动引擎逐笔核算佣金、印花税与滑点' },
        ],
      },
    },
    params: [['窗口', '20 日'], ['入场阈值', 'Z ≤ −2σ'], ['离场阈值', 'Z ≥ 0σ'], ['仓位', '0 / 1'], ['杠杆 / 做空', '禁用']],
    cost: '佣金万2.5双边(最低¥5) + 印花税万5仅卖出 + 滑点万2(含冲击)',
    nolookahead: 'Z-Score 只用过去 20 日窗口；状态机逐日推进，无未来数据引用。',
  },
}

"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type NullableNumber = number | null;

interface FundInput {
  code: string;
  name: string;
  type: string;
  amount: number;
  profit: number;
}

interface FundSearchResult {
  code: string;
  name: string;
  type: string;
  company: string;
  latestNav: NullableNumber;
  latestDate: string | null;
}

interface ChartPoint {
  date: string;
  nav: number;
  ma20: NullableNumber;
  ma60: NullableNumber;
  bollUpper: NullableNumber;
  bollLower: NullableNumber;
}

interface FundAnalysis {
  code: string;
  name: string;
  type: string;
  latestNav: number;
  latestDate: string;
  score: number;
  signal: "强势" | "偏强" | "中性" | "偏弱" | "弱势";
  trend: "上升" | "震荡" | "回撤";
  riskLabel: string;
  riskLevel: number;
  rsi: number;
  macd: number;
  volatility: number;
  sharpe: number;
  currentDrawdown: number;
  maxDrawdown: number;
  returns: {
    oneMonth: NullableNumber;
    threeMonth: NullableNumber;
    sixMonth: NullableNumber;
    oneYear: NullableNumber;
  };
  movingAverages: {
    ma5: NullableNumber;
    ma20: NullableNumber;
    ma60: NullableNumber;
  };
  amount: number;
  profit: number;
  reasons: string[];
  cautions: string[];
  chart: ChartPoint[];
}

interface PortfolioSummary {
  totalAmount: number;
  totalProfit: number;
  profitRate: NullableNumber;
  weightedScore: number;
  weightedVolatility: number;
  weightedDrawdown: number;
  concentration: number;
  riskLabel: string;
  breadth: number;
}

interface AnalysisResponse {
  generatedAt: string;
  results: FundAnalysis[];
  errors: Array<{ code: string; message: string }>;
  portfolio: PortfolioSummary;
  disclaimer: string;
}

const DEFAULT_FUNDS: FundInput[] = [
  {
    code: "006075",
    name: "博时标普500ETF联接C",
    type: "指数型-海外股票",
    amount: 20000,
    profit: 0,
  },
  {
    code: "160213",
    name: "国泰纳斯达克100指数",
    type: "指数型-海外股票",
    amount: 20000,
    profit: 0,
  },
  {
    code: "110017",
    name: "易方达增强回报债券A",
    type: "债券型",
    amount: 20000,
    profit: 0,
  },
  {
    code: "002963",
    name: "易方达黄金ETF联接C",
    type: "商品型",
    amount: 20000,
    profit: 0,
  },
];

const STORAGE_KEY = "fund-signal-lab-portfolio-v1";

function formatPercent(value: NullableNumber, withSign = true) {
  if (value === null || !Number.isFinite(value)) return "—";
  return `${withSign && value > 0 ? "+" : ""}${value.toFixed(2)}%`;
}

function formatMoney(value: number) {
  return new Intl.NumberFormat("zh-CN", {
    style: "currency",
    currency: "CNY",
    maximumFractionDigits: 0,
  }).format(value);
}

function tone(value: NullableNumber) {
  if (value === null || value === 0) return "neutral";
  return value > 0 ? "positive" : "negative";
}

function signalTone(signal: FundAnalysis["signal"]) {
  if (signal === "强势" || signal === "偏强") return "positive";
  if (signal === "弱势" || signal === "偏弱") return "negative";
  return "neutral";
}

function linePath(
  values: Array<number | null>,
  minimum: number,
  maximum: number,
  width: number,
  height: number,
  padding = 0,
) {
  const range = maximum - minimum || 1;
  let started = false;
  return values
    .map((value, index) => {
      if (value === null) {
        started = false;
        return "";
      }
      const x = padding + (index / Math.max(values.length - 1, 1)) * (width - padding * 2);
      const y = padding + ((maximum - value) / range) * (height - padding * 2);
      const command = started ? "L" : "M";
      started = true;
      return `${command}${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .filter(Boolean)
    .join(" ");
}

function Sparkline({ points, label }: { points: ChartPoint[]; label: string }) {
  const values = points.slice(-48).map((point) => point.nav);
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const rising = values.at(-1)! >= values[0];
  return (
    <svg
      className={`sparkline ${rising ? "is-up" : "is-down"}`}
      viewBox="0 0 140 48"
      role="img"
      aria-label={`${label}近 48 个交易日净值走势`}
    >
      <path d={linePath(values, minimum, maximum, 140, 48, 2)} />
    </svg>
  );
}

function DetailChart({ fund }: { fund: FundAnalysis }) {
  const width = 920;
  const height = 330;
  const padding = 26;
  const allValues = fund.chart.flatMap((point) =>
    [point.nav, point.ma20, point.ma60, point.bollUpper, point.bollLower].filter(
      (value): value is number => value !== null,
    ),
  );
  const minimum = Math.min(...allValues);
  const maximum = Math.max(...allValues);
  const series = [
    { key: "nav", label: "净值", values: fund.chart.map((point) => point.nav) },
    { key: "ma20", label: "MA20", values: fund.chart.map((point) => point.ma20) },
    { key: "ma60", label: "MA60", values: fund.chart.map((point) => point.ma60) },
    {
      key: "boll-upper",
      label: "布林上轨",
      values: fund.chart.map((point) => point.bollUpper),
    },
    {
      key: "boll-lower",
      label: "布林下轨",
      values: fund.chart.map((point) => point.bollLower),
    },
  ];

  return (
    <div className="detail-chart-wrap">
      <svg
        className="detail-chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${fund.name}最近 120 个交易日净值、均线与布林带走势`}
      >
        {[0.2, 0.4, 0.6, 0.8].map((ratio) => (
          <line
            key={ratio}
            x1={padding}
            x2={width - padding}
            y1={height * ratio}
            y2={height * ratio}
            className="chart-grid-line"
          />
        ))}
        {series.map((item) => (
          <path
            key={item.key}
            d={linePath(item.values, minimum, maximum, width, height, padding)}
            className={`chart-line chart-line-${item.key}`}
          />
        ))}
      </svg>
      <div className="chart-axis-labels" aria-hidden="true">
        <span>{fund.chart[0]?.date}</span>
        <span>净值区间 {minimum.toFixed(3)} — {maximum.toFixed(3)}</span>
        <span>{fund.chart.at(-1)?.date}</span>
      </div>
      <div className="chart-legend">
        {series.map((item) => (
          <span key={item.key} className={`legend-${item.key}`}>
            <i /> {item.label}
          </span>
        ))}
      </div>
    </div>
  );
}

function ScoreRing({ score }: { score: number }) {
  return (
    <div className="score-ring" style={{ "--score": score } as React.CSSProperties}>
      <div>
        <strong>{score}</strong>
        <span>/ 100</span>
      </div>
    </div>
  );
}

export function FundDashboard() {
  const [funds, setFunds] = useState<FundInput[]>(DEFAULT_FUNDS);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [activeCode, setActiveCode] = useState(DEFAULT_FUNDS[0].code);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState<FundSearchResult[]>([]);
  const [searching, setSearching] = useState(false);
  const [editorOpen, setEditorOpen] = useState(false);
  const initialized = useRef(false);

  const runAnalysis = useCallback(async (portfolio: FundInput[]) => {
    setLoading(true);
    setError("");
    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ funds: portfolio }),
      });
      const payload = (await response.json()) as AnalysisResponse & { error?: string };
      if (!response.ok) throw new Error(payload.error || "分析服务暂时不可用");
      setAnalysis(payload);
      setActiveCode((current) =>
        payload.results.some((item) => item.code === current)
          ? current
          : payload.results[0].code,
      );
      if (payload.errors.length) {
        setError(`${payload.errors.length} 只基金暂未取得完整数据，其余结果已更新。`);
      }
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "分析失败，请稍后重试");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (initialized.current) return;
    initialized.current = true;
    const timer = window.setTimeout(() => {
      let initial = DEFAULT_FUNDS;
      try {
        const stored = localStorage.getItem(STORAGE_KEY);
        if (stored) {
          const parsed = JSON.parse(stored) as FundInput[];
          if (Array.isArray(parsed) && parsed.length) {
            initial = parsed.slice(0, 8);
            setFunds(initial);
          }
        }
      } catch {
        // Storage is optional; the default portfolio remains usable.
      }
      void runAnalysis(initial);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [runAnalysis]);

  useEffect(() => {
    if (!initialized.current) return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(funds));
    } catch {
      // The portfolio still works for this session when storage is unavailable.
    }
  }, [funds]);

  useEffect(() => {
    const normalized = query.trim();
    if (normalized.length < 2) {
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setSearching(true);
      try {
        const response = await fetch(`/api/funds/search?q=${encodeURIComponent(normalized)}`, {
          signal: controller.signal,
        });
        const payload = (await response.json()) as { funds?: FundSearchResult[] };
        setSearchResults(payload.funds ?? []);
      } catch {
        if (!controller.signal.aborted) setSearchResults([]);
      } finally {
        if (!controller.signal.aborted) setSearching(false);
      }
    }, 360);

    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [query]);

  const handleQueryChange = (value: string) => {
    setQuery(value);
    if (value.trim().length < 2) {
      setSearchResults([]);
      setSearching(false);
    }
  };

  const activeFund = useMemo(
    () => analysis?.results.find((item) => item.code === activeCode) ?? analysis?.results[0],
    [activeCode, analysis],
  );

  const addFund = (fund: FundSearchResult) => {
    if (funds.some((item) => item.code === fund.code)) {
      setQuery("");
      setSearchResults([]);
      return;
    }
    if (funds.length >= 8) {
      setError("公开版一次最多分析 8 只基金。");
      return;
    }
    setFunds((current) => [
      ...current,
      { code: fund.code, name: fund.name, type: fund.type, amount: 0, profit: 0 },
    ]);
    setQuery("");
    setSearchResults([]);
    setEditorOpen(true);
  };

  const updateFund = (code: string, field: "amount" | "profit", value: string) => {
    const numeric = Number(value);
    setFunds((current) =>
      current.map((fund) =>
        fund.code === code
          ? { ...fund, [field]: Number.isFinite(numeric) ? numeric : 0 }
          : fund,
      ),
    );
  };

  const removeFund = (code: string) => {
    setFunds((current) => current.filter((fund) => fund.code !== code));
  };

  const exportCsv = () => {
    if (!analysis) return;
    const header = [
      "基金代码",
      "基金名称",
      "量化评分",
      "状态",
      "最新净值",
      "近1月",
      "近3月",
      "波动率",
      "当前回撤",
      "最大回撤",
      "RSI",
      "夏普比率",
    ];
    const rows = analysis.results.map((item) => [
      item.code,
      item.name,
      item.score,
      item.signal,
      item.latestNav,
      item.returns.oneMonth ?? "",
      item.returns.threeMonth ?? "",
      item.volatility,
      item.currentDrawdown,
      item.maxDrawdown,
      item.rsi,
      item.sharpe,
    ]);
    const csv = [header, ...rows]
      .map((row) => row.map((cell) => `"${String(cell).replaceAll('"', '""')}"`).join(","))
      .join("\n");
    const blob = new Blob([`\uFEFF${csv}`], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `基金量化分析-${new Date().toISOString().slice(0, 10)}.csv`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const generatedLabel = analysis
    ? new Intl.DateTimeFormat("zh-CN", {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      }).format(new Date(analysis.generatedAt))
    : "正在连接";

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="基金量化实验室首页">
          <span className="brand-mark">Q</span>
          <span>FUND SIGNAL LAB</span>
        </a>
        <nav aria-label="页面导航">
          <a href="#dashboard">分析台</a>
          <a href="#method">方法</a>
          <a href="#disclaimer">说明</a>
        </nav>
        <div className="market-status">
          <span /> 数据源已连接
        </div>
      </header>

      <section className="hero" id="top">
        <div className="hero-copy">
          <p className="kicker">PUBLIC FUND QUANT TOOL / 公开版</p>
          <h1>
            把基金净值，
            <span>拆成可以读懂的信号。</span>
          </h1>
          <p>
            从趋势、动能、波动与回撤四个维度观察基金状态。无需登录，
            组合数据只保存在你的浏览器中。
          </p>
        </div>
        <div className="hero-readout" aria-label="分析模型概览">
          <div className="readout-orbit"><span>4D</span></div>
          <dl>
            <div><dt>DATA</dt><dd>公开历史净值</dd></div>
            <div><dt>MODEL</dt><dd>趋势 · 动能 · 风险 · 回撤</dd></div>
            <div><dt>PRIVACY</dt><dd>持仓仅存本机</dd></div>
          </dl>
        </div>
      </section>

      <section className="workspace" id="dashboard">
        <div className="workspace-head">
          <div>
            <p className="section-label">01 / PORTFOLIO SCAN</p>
            <h2>组合信号台</h2>
          </div>
          <div className="analysis-time"><span /> 最近计算 {generatedLabel}</div>
        </div>

        <div className="control-panel">
          <div className="search-control">
            <label htmlFor="fund-search">添加基金</label>
            <div className="search-input-wrap">
              <input
                id="fund-search"
                type="search"
                value={query}
                onChange={(event) => handleQueryChange(event.target.value)}
                placeholder="输入 6 位代码或基金名称"
                autoComplete="off"
              />
              <span>{searching ? "搜索中" : "⌕"}</span>
            </div>
            {searchResults.length > 0 && (
              <div className="search-results" role="listbox" aria-label="基金搜索结果">
                {searchResults.map((fund) => (
                  <button key={fund.code} type="button" onClick={() => addFund(fund)}>
                    <span><strong>{fund.name}</strong><small>{fund.type}</small></span>
                    <span><b>{fund.code}</b><small>{fund.latestNav ?? "—"}</small></span>
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className="control-actions">
            <button className="button button-muted" type="button" onClick={() => setEditorOpen((open) => !open)}>
              {editorOpen ? "收起组合" : `编辑组合 · ${funds.length}`}
            </button>
            <button
              className="button button-primary"
              type="button"
              disabled={loading || funds.length === 0}
              onClick={() => void runAnalysis(funds)}
            >
              {loading ? "计算中…" : "重新分析"}<span>↗</span>
            </button>
          </div>
        </div>

        {editorOpen && (
          <div className="portfolio-editor">
            <div className="editor-head">
              <div><strong>我的观察组合</strong><span>金额与盈亏可选，仅用于组合加权</span></div>
              <span>{funds.length} / 8</span>
            </div>
            <div className="fund-editor-list">
              {funds.map((fund) => (
                <div className="fund-editor-row" key={fund.code}>
                  <div><b>{fund.code}</b><span>{fund.name}</span></div>
                  <label>
                    <span>持有金额</span>
                    <input type="number" min="0" step="100" value={fund.amount} onChange={(event) => updateFund(fund.code, "amount", event.target.value)} />
                  </label>
                  <label>
                    <span>累计盈亏</span>
                    <input type="number" step="10" value={fund.profit} onChange={(event) => updateFund(fund.code, "profit", event.target.value)} />
                  </label>
                  <button type="button" onClick={() => removeFund(fund.code)} aria-label={`移除${fund.name}`}>移除</button>
                </div>
              ))}
            </div>
            <p>数据会自动保存在当前浏览器，不会上传账户或身份信息。</p>
          </div>
        )}

        {error && <div className="notice" role="status"><span>!</span>{error}</div>}

        {loading && !analysis ? (
          <div className="loading-grid" aria-live="polite" aria-label="正在加载基金分析">
            <div /><div /><div /><div />
          </div>
        ) : analysis ? (
          <>
            <div className="overview-grid">
              <article className="overview-primary">
                <div className="overview-copy">
                  <p>COMPOSITE SIGNAL</p>
                  <h3>{analysis.portfolio.weightedScore >= 61 ? "组合动能偏强" : analysis.portfolio.weightedScore <= 44 ? "组合动能承压" : "组合处于观察区"}</h3>
                  <span>{analysis.portfolio.riskLabel} · {analysis.results.length} 只基金</span>
                </div>
                <ScoreRing score={analysis.portfolio.weightedScore} />
              </article>
              <article className="metric-card"><span>组合规模</span><strong>{formatMoney(analysis.portfolio.totalAmount)}</strong><small>本地录入金额</small></article>
              <article className="metric-card"><span>累计盈亏</span><strong className={tone(analysis.portfolio.totalProfit)}>{formatMoney(analysis.portfolio.totalProfit)}</strong><small>{formatPercent(analysis.portfolio.profitRate)}</small></article>
              <article className="metric-card"><span>加权波动</span><strong>{analysis.portfolio.weightedVolatility.toFixed(2)}%</strong><small>年化估算</small></article>
              <article className="metric-card"><span>强势广度</span><strong>{analysis.portfolio.breadth.toFixed(0)}%</strong><small>评分 ≥ 55</small></article>
              <article className="metric-card"><span>最高集中度</span><strong>{analysis.portfolio.concentration.toFixed(0)}%</strong><small>{analysis.portfolio.concentration > 45 ? "注意单一集中" : "结构相对分散"}</small></article>
            </div>

            <div className="result-toolbar">
              <div><p className="section-label">02 / SIGNAL BOARD</p><h2>基金信号板</h2></div>
              <button type="button" className="text-button" onClick={exportCsv}>导出 CSV ↗</button>
            </div>

            <div className="fund-grid">
              {analysis.results.map((fund) => (
                <button
                  className={`fund-card ${fund.code === activeFund?.code ? "is-active" : ""}`}
                  key={fund.code}
                  type="button"
                  onClick={() => setActiveCode(fund.code)}
                  aria-pressed={fund.code === activeFund?.code}
                >
                  <div className="fund-card-head"><span>{fund.code}</span><span className={`signal-chip ${signalTone(fund.signal)}`}>{fund.signal}</span></div>
                  <h3>{fund.name}</h3>
                  <p>{fund.type}</p>
                  <Sparkline points={fund.chart} label={fund.name} />
                  <div className="fund-card-score"><strong>{fund.score}</strong><span>量化评分</span><b>{fund.trend}</b></div>
                  <dl>
                    <div><dt>近 1 月</dt><dd className={tone(fund.returns.oneMonth)}>{formatPercent(fund.returns.oneMonth)}</dd></div>
                    <div><dt>当前回撤</dt><dd className={tone(fund.currentDrawdown)}>{formatPercent(fund.currentDrawdown)}</dd></div>
                    <div><dt>波动率</dt><dd>{fund.volatility.toFixed(2)}%</dd></div>
                  </dl>
                </button>
              ))}
            </div>

            {activeFund && (
              <section className="detail-panel" aria-labelledby="detail-title">
                <div className="detail-head">
                  <div>
                    <p>{activeFund.code} · {activeFund.type}</p>
                    <h2 id="detail-title">{activeFund.name}</h2>
                    <span>净值 {activeFund.latestNav.toFixed(4)} · 更新于 {activeFund.latestDate}</span>
                  </div>
                  <div className={`detail-signal ${signalTone(activeFund.signal)}`}><span>{activeFund.trend}</span><strong>{activeFund.signal}</strong></div>
                </div>
                <DetailChart fund={activeFund} />
                <div className="detail-metrics">
                  <div><span>1 MONTH</span><strong className={tone(activeFund.returns.oneMonth)}>{formatPercent(activeFund.returns.oneMonth)}</strong></div>
                  <div><span>3 MONTHS</span><strong className={tone(activeFund.returns.threeMonth)}>{formatPercent(activeFund.returns.threeMonth)}</strong></div>
                  <div><span>6 MONTHS</span><strong className={tone(activeFund.returns.sixMonth)}>{formatPercent(activeFund.returns.sixMonth)}</strong></div>
                  <div><span>SHARPE</span><strong>{activeFund.sharpe.toFixed(2)}</strong></div>
                  <div><span>RSI / 14</span><strong>{activeFund.rsi.toFixed(1)}</strong></div>
                  <div><span>MAX DRAWDOWN</span><strong className="negative">{formatPercent(activeFund.maxDrawdown)}</strong></div>
                </div>
                <div className="insight-grid">
                  <div className="insight-box insight-positive"><span>支持因素</span>{activeFund.reasons.length ? <ul>{activeFund.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul> : <p>当前没有明显的正向技术信号。</p>}</div>
                  <div className="insight-box insight-caution"><span>风险观察</span>{activeFund.cautions.length ? <ul>{activeFund.cautions.map((caution) => <li key={caution}>{caution}</li>)}</ul> : <p>当前主要技术风险处于可观察区间。</p>}</div>
                </div>
              </section>
            )}
          </>
        ) : null}
      </section>

      <section className="method-section" id="method">
        <div className="method-head"><p className="section-label">03 / METHODOLOGY</p><h2>不是预测未来，<br />而是读懂当下。</h2><p>评分将四类历史指标压缩为 0—100 的观察信号。它适合辅助复盘，不适合替代投资决策。</p></div>
        <div className="method-grid">
          <article><span>01</span><h3>趋势</h3><p>比较最新净值与 MA20、MA60 的位置关系，识别上升、震荡或回撤阶段。</p><b>MA 20 / 60</b></article>
          <article><span>02</span><h3>动能</h3><p>结合 MACD 柱值、RSI 与阶段收益，判断价格变化是否仍具有持续性。</p><b>MACD · RSI 14</b></article>
          <article><span>03</span><h3>风险</h3><p>使用日收益标准差估算年化波动，并按波动和最大回撤给出风险级别。</p><b>VOL · SHARPE</b></article>
          <article><span>04</span><h3>回撤</h3><p>从历史高点测量当前和最大跌幅，避免只看收益而忽略过程风险。</p><b>CURRENT / MAX DD</b></article>
        </div>
      </section>

      <section className="disclaimer-section" id="disclaimer">
        <div><p className="section-label">IMPORTANT NOTE</p><h2>先理解风险，<br />再使用数据。</h2></div>
        <div><p>本工具使用公开历史净值数据，可能存在延迟、缺失或第三方接口暂时不可用的情况。所有评分、状态和图表仅用于个人学习、策略研究与信息展示，不构成收益承诺、基金推荐或投资建议。</p><p>市场有风险，投资需谨慎。做出交易决定前，请结合基金公告、费用、流动性、个人风险承受能力及持有期限独立判断。</p></div>
      </section>

      <footer>
        <div className="brand"><span className="brand-mark">Q</span><span>FUND SIGNAL LAB</span></div>
        <p>公开数据 · 本地组合 · 量化观察</p>
        <a href="#top">BACK TO TOP ↑</a>
      </footer>
    </main>
  );
}

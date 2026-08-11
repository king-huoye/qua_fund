const HISTORY_SCRIPT_ENDPOINT = "https://fund.eastmoney.com/pingzhongdata";
const LATEST_HISTORY_ENDPOINT = "https://api.fund.eastmoney.com/f10/lsjz";
const SEARCH_ENDPOINT =
  "https://fundsuggest.eastmoney.com/FundSearch/api/FundSearchAPI.ashx";

const REQUEST_HEADERS = {
  Accept: "application/json, text/plain, */*",
  "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
  Referer: "https://fund.eastmoney.com/",
  "User-Agent":
    "Mozilla/5.0 (compatible; FundSignalLab/1.0; +https://fund.eastmoney.com/)",
};

const RISK_FREE_RATE = 0.025;
const TRADING_DAYS = 252;
const CACHE_TTL = 5 * 60 * 1000;

type NullableNumber = number | null;

interface CacheEntry<T> {
  expiresAt: number;
  value: T;
}

interface HistoryPoint {
  date: string;
  nav: number;
}

export interface FundInput {
  code: string;
  name?: string;
  type?: string;
  amount?: number;
  profit?: number;
}

export interface FundSearchResult {
  code: string;
  name: string;
  type: string;
  company: string;
  latestNav: NullableNumber;
  latestDate: string | null;
}

export interface ChartPoint {
  date: string;
  nav: number;
  ma20: NullableNumber;
  ma60: NullableNumber;
  bollUpper: NullableNumber;
  bollLower: NullableNumber;
}

export interface FundAnalysis {
  code: string;
  name: string;
  type: string;
  latestNav: number;
  latestDate: string;
  score: number;
  signal: "强势" | "偏强" | "中性" | "偏弱" | "弱势";
  trend: "上升" | "震荡" | "回撤";
  riskLabel: "低波动" | "中低波动" | "中等波动" | "较高波动" | "高波动";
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

export interface PortfolioSummary {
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

const historyCache = new Map<string, CacheEntry<HistoryPoint[]>>();
const searchCache = new Map<string, CacheEntry<FundSearchResult[]>>();

function finite(value: unknown): number | null {
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function round(value: number, digits = 2): number {
  const factor = 10 ** digits;
  return Math.round((value + Number.EPSILON) * factor) / factor;
}

function mean(values: number[]): number {
  return values.length
    ? values.reduce((sum, value) => sum + value, 0) / values.length
    : 0;
}

function standardDeviation(values: number[]): number {
  if (values.length < 2) return 0;
  const average = mean(values);
  const variance =
    values.reduce((sum, value) => sum + (value - average) ** 2, 0) /
    (values.length - 1);
  return Math.sqrt(variance);
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(Math.max(value, minimum), maximum);
}

function percentChange(current: number, previous?: number): number | null {
  if (!previous || previous === 0) return null;
  return ((current / previous) - 1) * 100;
}

async function cached<T>(
  cache: Map<string, CacheEntry<T>>,
  key: string,
  loader: () => Promise<T>,
): Promise<T> {
  const hit = cache.get(key);
  if (hit && hit.expiresAt > Date.now()) return hit.value;
  const value = await loader();
  cache.set(key, { value, expiresAt: Date.now() + CACHE_TTL });
  return value;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url, {
    headers: REQUEST_HEADERS,
    signal: AbortSignal.timeout(12_000),
  });
  if (!response.ok) {
    throw new Error(`行情服务暂时不可用（${response.status}）`);
  }
  return (await response.json()) as T;
}

export async function searchFunds(query: string): Promise<FundSearchResult[]> {
  const normalized = query.trim().slice(0, 24);
  if (!normalized) return [];

  return cached(searchCache, normalized.toLowerCase(), async () => {
    const url = new URL(SEARCH_ENDPOINT);
    url.searchParams.set("m", "1");
    url.searchParams.set("key", normalized);

    const payload = await fetchJson<{
      ErrCode?: number;
      Datas?: Array<{
        CODE?: string;
        NAME?: string;
        CATEGORYDESC?: string;
        FundBaseInfo?: {
          FTYPE?: string;
          JJGS?: string;
          DWJZ?: string | number;
          FSRQ?: string;
        };
      }>;
    }>(url.toString());

    if (payload.ErrCode !== 0 || !Array.isArray(payload.Datas)) return [];

    return payload.Datas.filter(
      (item) => /^\d{6}$/.test(item.CODE ?? "") && item.NAME,
    )
      .slice(0, 8)
      .map((item) => ({
        code: item.CODE!,
        name: item.NAME!,
        type: item.FundBaseInfo?.FTYPE || item.CATEGORYDESC || "公募基金",
        company: item.FundBaseInfo?.JJGS || "",
        latestNav: finite(item.FundBaseInfo?.DWJZ),
        latestDate: item.FundBaseInfo?.FSRQ || null,
      }));
  });
}

async function fetchHistory(code: string): Promise<HistoryPoint[]> {
  return cached(historyCache, code, async () => {
    const url = `${HISTORY_SCRIPT_ENDPOINT}/${code}.js?v=${Date.now()}`;
    const latestUrl = new URL(LATEST_HISTORY_ENDPOINT);
    latestUrl.searchParams.set("fundCode", code);
    latestUrl.searchParams.set("pageIndex", "1");
    latestUrl.searchParams.set("pageSize", "20");
    latestUrl.searchParams.set("startDate", "");
    latestUrl.searchParams.set("endDate", "");

    const [response, latestPayload] = await Promise.all([
      fetch(url, {
        headers: { ...REQUEST_HEADERS, Referer: `https://fund.eastmoney.com/${code}.html` },
        signal: AbortSignal.timeout(12_000),
      }),
      fetchJson<{
        Data?: { LSJZList?: Array<{ FSRQ?: string; DWJZ?: string | number }> };
      }>(latestUrl.toString()).catch(() => null),
    ]);
    if (!response.ok) {
      throw new Error(`行情服务暂时不可用（${response.status}）`);
    }
    const script = await response.text();
    const match = script.match(/var\s+Data_netWorthTrend\s*=\s*(\[[\s\S]*?\]);/);
    if (!match) throw new Error("没有获取到有效的历史净值");

    let rows: Array<{ x?: number; y?: number }>;
    try {
      rows = JSON.parse(match[1]) as Array<{ x?: number; y?: number }>;
    } catch {
      throw new Error("历史净值格式暂时无法解析");
    }

    const history = rows
      .map((row) => ({
        date: row.x ? new Date(row.x).toISOString().slice(0, 10) : "",
        nav: finite(row.y),
      }))
      .filter(
        (row): row is { date: string; nav: number } =>
          Boolean(row.date) && row.nav !== null && row.nav > 0,
      )
      .sort((a, b) => a.date.localeCompare(b.date));

    const merged = new Map(history.map((point) => [point.date, point]));
    for (const row of latestPayload?.Data?.LSJZList ?? []) {
      const nav = finite(row.DWJZ);
      if (row.FSRQ && nav !== null && nav > 0) {
        merged.set(row.FSRQ, { date: row.FSRQ, nav });
      }
    }
    const completeHistory = [...merged.values()].sort((a, b) => a.date.localeCompare(b.date));

    if (completeHistory.length < 30) {
      throw new Error("历史净值不足，暂时无法完成量化分析");
    }
    return completeHistory;
  });
}

function rollingMean(values: number[], window: number): Array<number | null> {
  let running = 0;
  return values.map((value, index) => {
    running += value;
    if (index >= window) running -= values[index - window];
    return index >= window - 1 ? running / window : null;
  });
}

function rollingStd(values: number[], window: number): Array<number | null> {
  return values.map((_, index) => {
    if (index < window - 1) return null;
    return standardDeviation(values.slice(index - window + 1, index + 1));
  });
}

function ema(values: number[], period: number): number[] {
  const multiplier = 2 / (period + 1);
  const output: number[] = [];
  values.forEach((value, index) => {
    output.push(index === 0 ? value : value * multiplier + output[index - 1] * (1 - multiplier));
  });
  return output;
}

function calculateRsi(values: number[], period = 14): number {
  if (values.length <= period) return 50;
  const changes = values
    .slice(-period - 1)
    .slice(1)
    .map((value, index) => value - values[values.length - period - 1 + index]);
  const gains = changes.map((value) => Math.max(value, 0));
  const losses = changes.map((value) => Math.max(-value, 0));
  const averageGain = mean(gains);
  const averageLoss = mean(losses);
  if (averageLoss === 0) return 100;
  const relativeStrength = averageGain / averageLoss;
  return 100 - 100 / (1 + relativeStrength);
}

function drawdown(values: number[]): { current: number; maximum: number } {
  let peak = values[0];
  let maximum = 0;
  let current = 0;
  values.forEach((value) => {
    peak = Math.max(peak, value);
    const valueDrawdown = (value / peak - 1) * 100;
    maximum = Math.min(maximum, valueDrawdown);
    current = valueDrawdown;
  });
  return { current, maximum };
}

function returnAt(values: number[], periods: number): number | null {
  if (values.length <= periods) return null;
  return percentChange(values.at(-1)!, values.at(-periods - 1));
}

function signalFromScore(score: number): FundAnalysis["signal"] {
  if (score >= 76) return "强势";
  if (score >= 61) return "偏强";
  if (score <= 30) return "弱势";
  if (score <= 44) return "偏弱";
  return "中性";
}

function riskFrom(volatility: number, maximumDrawdown: number) {
  const drawdownRisk = Math.abs(maximumDrawdown);
  const raw =
    volatility >= 35 || drawdownRisk >= 35
      ? 5
      : volatility >= 25 || drawdownRisk >= 25
        ? 4
        : volatility >= 16 || drawdownRisk >= 16
          ? 3
          : volatility >= 9 || drawdownRisk >= 9
            ? 2
            : 1;
  const labels: Record<number, FundAnalysis["riskLabel"]> = {
    1: "低波动",
    2: "中低波动",
    3: "中等波动",
    4: "较高波动",
    5: "高波动",
  };
  return { level: raw, label: labels[raw] };
}

export async function analyzeFund(input: FundInput): Promise<FundAnalysis> {
  if (!/^\d{6}$/.test(input.code)) throw new Error("基金代码格式不正确");

  const history = await fetchHistory(input.code);
  const values = history.map((point) => point.nav);
  const latest = values.at(-1)!;
  const ma5 = rollingMean(values, 5);
  const ma20 = rollingMean(values, 20);
  const ma60 = rollingMean(values, 60);
  const std20 = rollingStd(values, 20);
  const ema12 = ema(values, 12);
  const ema26 = ema(values, 26);
  const macdSeries = ema12.map((value, index) => value - ema26[index]);
  const macdSignal = ema(macdSeries, 9);
  const macdHistogram = macdSeries.at(-1)! - macdSignal.at(-1)!;
  const rsi = calculateRsi(values);
  const dailyReturns = values.slice(1).map((value, index) => value / values[index] - 1);
  const volatility = standardDeviation(dailyReturns) * Math.sqrt(TRADING_DAYS) * 100;
  const annualReturn = mean(dailyReturns) * TRADING_DAYS;
  const sharpe = volatility > 0 ? (annualReturn - RISK_FREE_RATE) / (volatility / 100) : 0;
  const dd = drawdown(values);
  const returns = {
    oneMonth: returnAt(values, 22),
    threeMonth: returnAt(values, 66),
    sixMonth: returnAt(values, 132),
    oneYear: returnAt(values, 252),
  };

  let score = 50;
  const reasons: string[] = [];
  const cautions: string[] = [];

  if (latest > (ma20.at(-1) ?? latest)) {
    score += 9;
    reasons.push("净值运行在 MA20 上方");
  } else {
    score -= 9;
    cautions.push("净值位于 MA20 下方");
  }
  if (latest > (ma60.at(-1) ?? latest)) {
    score += 8;
    reasons.push("中期趋势保持在 MA60 上方");
  } else {
    score -= 8;
    cautions.push("中期趋势尚未站上 MA60");
  }
  if (macdHistogram > 0) {
    score += 8;
    reasons.push("MACD 动能为正");
  } else {
    score -= 8;
    cautions.push("MACD 动能偏弱");
  }
  if (rsi >= 45 && rsi <= 68) {
    score += 7;
    reasons.push("RSI 处于相对健康区间");
  } else if (rsi > 75) {
    score -= 8;
    cautions.push("RSI 较高，短期可能过热");
  } else if (rsi < 30) {
    score -= 4;
    cautions.push("RSI 较低，弱势尚未扭转");
  }
  if ((returns.oneMonth ?? 0) > 0) {
    score += clamp((returns.oneMonth ?? 0) * 0.7, 2, 8);
    reasons.push("近一个月收益为正");
  } else {
    score += clamp((returns.oneMonth ?? 0) * 0.7, -8, -2);
    cautions.push("近一个月收益承压");
  }
  if (volatility > 30) {
    score -= 5;
    cautions.push("年化波动率较高");
  }

  score = Math.round(clamp(score, 5, 95));
  const signal = signalFromScore(score);
  const risk = riskFrom(volatility, dd.maximum);
  const trend: FundAnalysis["trend"] =
    latest > (ma20.at(-1) ?? latest) && (ma20.at(-1) ?? latest) > (ma60.at(-1) ?? latest)
      ? "上升"
      : dd.current < -8 || latest < (ma60.at(-1) ?? latest)
        ? "回撤"
        : "震荡";

  const chartStart = Math.max(history.length - 120, 0);
  const chart = history.slice(chartStart).map((point, visibleIndex) => {
    const index = chartStart + visibleIndex;
    const mid = ma20[index];
    const deviation = std20[index];
    return {
      date: point.date,
      nav: round(point.nav, 4),
      ma20: mid === null ? null : round(mid, 4),
      ma60: ma60[index] === null ? null : round(ma60[index]!, 4),
      bollUpper:
        mid === null || deviation === null ? null : round(mid + deviation * 2, 4),
      bollLower:
        mid === null || deviation === null ? null : round(mid - deviation * 2, 4),
    };
  });

  return {
    code: input.code,
    name: input.name?.trim() || `基金 ${input.code}`,
    type: input.type?.trim() || "公募基金",
    latestNav: round(latest, 4),
    latestDate: history.at(-1)!.date,
    score,
    signal,
    trend,
    riskLabel: risk.label,
    riskLevel: risk.level,
    rsi: round(rsi),
    macd: round(macdHistogram, 4),
    volatility: round(volatility),
    sharpe: round(sharpe),
    currentDrawdown: round(dd.current),
    maxDrawdown: round(dd.maximum),
    returns: {
      oneMonth: returns.oneMonth === null ? null : round(returns.oneMonth),
      threeMonth: returns.threeMonth === null ? null : round(returns.threeMonth),
      sixMonth: returns.sixMonth === null ? null : round(returns.sixMonth),
      oneYear: returns.oneYear === null ? null : round(returns.oneYear),
    },
    movingAverages: {
      ma5: ma5.at(-1) === null ? null : round(ma5.at(-1)!, 4),
      ma20: ma20.at(-1) === null ? null : round(ma20.at(-1)!, 4),
      ma60: ma60.at(-1) === null ? null : round(ma60.at(-1)!, 4),
    },
    amount: Math.max(finite(input.amount) ?? 0, 0),
    profit: finite(input.profit) ?? 0,
    reasons: reasons.slice(0, 4),
    cautions: cautions.slice(0, 4),
    chart,
  };
}

export function calculatePortfolio(results: FundAnalysis[]): PortfolioSummary {
  const totalAmount = results.reduce((sum, item) => sum + item.amount, 0);
  const totalProfit = results.reduce((sum, item) => sum + item.profit, 0);
  const fallbackWeight = results.length ? 1 / results.length : 0;
  const weightOf = (item: FundAnalysis) =>
    totalAmount > 0 ? item.amount / totalAmount : fallbackWeight;
  const weightedScore = results.reduce(
    (sum, item) => sum + item.score * weightOf(item),
    0,
  );
  const weightedVolatility = results.reduce(
    (sum, item) => sum + item.volatility * weightOf(item),
    0,
  );
  const weightedDrawdown = results.reduce(
    (sum, item) => sum + item.currentDrawdown * weightOf(item),
    0,
  );
  const concentration = results.length
    ? Math.max(...results.map((item) => weightOf(item))) * 100
    : 0;
  const breadth = results.length
    ? (results.filter((item) => item.score >= 55).length / results.length) * 100
    : 0;

  return {
    totalAmount: round(totalAmount),
    totalProfit: round(totalProfit),
    profitRate: totalAmount > 0 ? round((totalProfit / totalAmount) * 100) : null,
    weightedScore: Math.round(weightedScore),
    weightedVolatility: round(weightedVolatility),
    weightedDrawdown: round(weightedDrawdown),
    concentration: round(concentration),
    riskLabel:
      weightedVolatility >= 28
        ? "高波动组合"
        : weightedVolatility >= 18
          ? "中高波动组合"
          : weightedVolatility >= 10
            ? "均衡波动组合"
            : "稳健波动组合",
    breadth: round(breadth),
  };
}

"""
trading_agent.py  —  Trading Agent 增强模块 v2.1
在原有 fund_monitor.py 基础上叠加：
  1. AI 决策层   ：阿里云千问（DashScope OpenAI 兼容模式）驱动信号
  2. 风险管理层  ：Kelly 仓位、ATR 动态止损、多级止盈、VaR 风险评估
  3. 组合管理    ：相关性矩阵、有效前沿优化建议、集中度预警
  4. JSON 导出   ：供 Artifact 看板消费

使用方式：
    from trading_agent import AgentConfig, run_with_agent

    cfg = AgentConfig(api_key="sk-xxx")
    run_with_agent(cfg, export_json=True)

支持的千问模型（model 字段）：
    qwen-turbo         最快，适合批量
    qwen-plus          均衡，推荐默认
    qwen-max           最强，适合精细分析
    qwen-long          超长上下文
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# ── 导入原有模块（确保与 fund_monitor.py 在同一目录）──────────────────────
from fund_monitor_v3 import (
    FUND_LIST,
    ProxyConfig,
    analyze_fund,
    create_session,
    fetch_realtime_batch,
    fetch_fund_info,
    is_nan,
)


# ══════════════════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════════════════

@dataclass
class AgentConfig:
    """Trading Agent 运行配置"""
    # ── AI 接口（千问 / DashScope OpenAI 兼容模式）──────────────
    api_key: str = "sk-your-dashscope-key-here"
    # 国际站用 dashscope-intl，国内站用 dashscope
    base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen-plus"          # 可选：qwen-turbo / qwen-plus / qwen-max
    ai_timeout: int = 60              # 请求超时秒数

    # ── 风险管理 ─────────────────────────────────────────────────
    total_capital: float = 100_000.0              # 总资金（元）
    max_single_position_pct: float = 0.20         # 单只最大仓位比例
    max_portfolio_risk_pct: float = 0.05          # 组合最大日风险（VaR 95%）
    max_drawdown_threshold: float = -0.10         # 回撤熔断线（-10%）
    risk_free_rate: float = 0.025                 # 无风险利率（年化）
    kelly_fraction_cap: float = 0.50              # Kelly 最大上限
    use_half_kelly: bool = True                   # 是否使用半 Kelly（更保守）
    atr_periods: int = 14                         # ATR 周期（动态止损）
    atr_multiplier: float = 2.5                   # ATR 止损倍数
    take_profit_levels: List[float] = field(      # 多级止盈比例（R 倍数）
        default_factory=lambda: [0.5, 1.0, 1.5]
    )
    staged_buy_splits: int = 3                    # 分批建仓次数

    # ── 组合风险 ─────────────────────────────────────────────────
    max_sector_concentration: float = 0.40        # 同类型基金最大集中度

    # ── 代理 ─────────────────────────────────────────────────────
    proxy: Optional[ProxyConfig] = None


# ══════════════════════════════════════════════════════════════════
#  增强风险管理层
# ══════════════════════════════════════════════════════════════════

@dataclass
class StopLossLevel:
    """止损档位"""
    label: str
    nav: float
    pct_from_current: float
    loss_amount: float
    trigger_reason: str


@dataclass
class TakeProfitLevel:
    """止盈档位"""
    label: str
    nav: float
    pct_from_current: float
    profit_amount: float
    action: str


@dataclass
class PositionAdvice:
    fund_code: str
    fund_name: str
    signal: str
    kelly_fraction: float
    suggested_amount: float
    suggested_shares: float
    per_tranche_amount: float
    tranches: int
    stop_losses: List[StopLossLevel]
    take_profits: List[TakeProfitLevel]
    max_loss_amount: float
    risk_reward_ratio: float
    var_95: float
    expected_annual_return: float
    fuse_triggered: bool
    fuse_reason: str
    advice_text: str
    execution_plan: str


def _calc_atr(df: pd.DataFrame, periods: int = 14) -> float:
    """计算平均真实波幅（ATR），df 需含 nav 列"""
    if df is None or len(df) < periods + 1:
        return float("nan")
    highs = df["nav"].rolling(2).max()
    lows  = df["nav"].rolling(2).min()
    prev_close = df["nav"].shift(1)
    tr = pd.concat([
        highs - lows,
        (highs - prev_close).abs(),
        (lows  - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(periods).mean().iloc[-1]
    return round(float(atr), 6) if not math.isnan(atr) else float("nan")


def _calc_var_95(vol_annual_pct: float, amount: float) -> float:
    """
    参数法 VaR（正态分布假设）
    VaR_95_daily = amount × (日波动率 × 1.645)
    """
    if math.isnan(vol_annual_pct) or vol_annual_pct <= 0 or amount <= 0:
        return 0.0
    daily_vol = vol_annual_pct / 100 / math.sqrt(252)
    return round(amount * daily_vol * 1.645, 2)


def _kelly_fraction(win_rate: float, win_loss_ratio: float) -> float:
    """Kelly 公式：f* = (b×p − q) / b"""
    if win_loss_ratio <= 0 or not (0 < win_rate < 1):
        return 0.0
    b, p, q = win_loss_ratio, win_rate, 1 - win_rate
    f = (b * p - q) / b
    return max(0.0, min(f, 1.0))


def _estimate_win_rate(
    signal_score: int,
    momentum: int,
    rsi: float,
    sharpe: float,
    cur_drawdown: float,
) -> Tuple[float, str]:
    """多因子胜率估算（启发式）"""
    base = 0.50
    reasons = []

    score_adj = signal_score * 0.03
    base += score_adj
    if signal_score > 2:
        reasons.append(f"量化信号偏多（+{signal_score}分）")
    elif signal_score < -2:
        reasons.append(f"量化信号偏空（{signal_score}分）")

    if momentum > 65:
        base += 0.06
        reasons.append("动量强势（>65）")
    elif momentum > 55:
        base += 0.03
    elif momentum < 35:
        base -= 0.06
        reasons.append("动量疲弱（<35）")
    elif momentum < 45:
        base -= 0.03

    if not math.isnan(rsi):
        if rsi < 30:
            base += 0.07
            reasons.append(f"RSI严重超卖（{rsi:.0f}）")
        elif rsi < 40:
            base += 0.04
        elif rsi > 75:
            base -= 0.07
            reasons.append(f"RSI严重超买（{rsi:.0f}）")
        elif rsi > 65:
            base -= 0.04

    if not math.isnan(sharpe):
        if sharpe > 1.5:
            base += 0.05
            reasons.append(f"历史夏普优秀（{sharpe:.2f}）")
        elif sharpe > 0.8:
            base += 0.02
        elif sharpe < 0:
            base -= 0.05
            reasons.append(f"历史夏普为负（{sharpe:.2f}）")

    if cur_drawdown < -15:
        base += 0.03
        reasons.append(f"处于深度回撤区（{cur_drawdown:.1f}%），均值回归概率提升")
    elif cur_drawdown > -3:
        base -= 0.02

    win_rate = max(0.28, min(0.78, base))
    return round(win_rate, 3), "；".join(reasons) if reasons else "基础胜率估算"


def calc_position_advice(
    result: Dict[str, Any],
    cfg: AgentConfig,
) -> PositionAdvice:
    """为单只基金计算专业仓位建议（含多级止损止盈、ATR、VaR）"""
    code = result["code"]
    name = result["name"]
    signal_info = result["signal"]
    signal = signal_info["signal"]
    score = signal_info["score"]
    nav = result["latest_nav"]
    drawdown_cur = result["drawdown"]["current_drawdown"]
    drawdown_max = result["drawdown"]["max_drawdown"]
    momentum = result["momentum"]
    rsi = result.get("rsi", float("nan"))
    sharpe = result.get("sharpe", float("nan"))
    vol = result.get("volatility", float("nan"))
    df = result.get("_df")

    # ── 1. 熔断检查 ──────────────────────────────────────────────
    fuse_reason = ""
    fuse = False
    dd_pct = drawdown_cur / 100
    if dd_pct < cfg.max_drawdown_threshold:
        fuse = True
        fuse_reason = (
            f"当前回撤 {drawdown_cur}% 已触及熔断线 "
            f"{cfg.max_drawdown_threshold * 100}%，强制止损"
        )
    if not math.isnan(rsi) and rsi > 82 and momentum > 78:
        fuse = True
        fuse_reason = f"RSI={rsi:.0f} 且动量={momentum} 双重极端超买，风控禁止追高"

    if fuse:
        return PositionAdvice(
            fund_code=code, fund_name=name, signal="卖出",
            kelly_fraction=0.0, suggested_amount=0.0, suggested_shares=0.0,
            per_tranche_amount=0.0, tranches=0,
            stop_losses=[], take_profits=[],
            max_loss_amount=0.0, risk_reward_ratio=0.0,
            var_95=0.0, expected_annual_return=0.0,
            fuse_triggered=True, fuse_reason=fuse_reason,
            advice_text=f"⚠️ 熔断触发：{fuse_reason}",
            execution_plan="立即执行全额止损出场，不得犹豫",
        )

    # ── 2. 胜率 & 盈亏比估算 ─────────────────────────────────────
    win_rate, wr_reason = _estimate_win_rate(score, momentum, rsi, sharpe, drawdown_cur)

    if not math.isnan(sharpe) and sharpe > 0:
        rr = max(1.0, min(sharpe * 0.85, 3.5))
    else:
        ret_3m = result["returns"].get("3m") or 0
        rr = max(1.0, min(abs(ret_3m) / max(abs(drawdown_max), 1) * 2, 3.0))

    # ── 3. Kelly 仓位计算 ────────────────────────────────────────
    kelly_full = _kelly_fraction(win_rate, rr)
    kelly = kelly_full * 0.5 if cfg.use_half_kelly else kelly_full

    signal_cap = {
        "买入":    1.0,
        "分批买入": 0.70,
        "持有":    0.35,
        "观察":    0.10,
        "减持":    0.0,
        "卖出":    0.0,
    }
    kelly *= signal_cap.get(signal, 0.5)
    kelly = min(kelly, cfg.max_single_position_pct, cfg.kelly_fraction_cap)

    # ── 4. 金额 & 份额 & 分批 ────────────────────────────────────
    amount = round(cfg.total_capital * kelly, 2)
    shares = round(amount / nav, 2) if nav > 0 else 0.0
    tranches = cfg.staged_buy_splits if signal == "分批买入" else 1
    per_tranche = round(amount / tranches, 2)

    # ── 5. ATR 动态止损 ──────────────────────────────────────────
    atr = _calc_atr(df, cfg.atr_periods) if df is not None else float("nan")
    daily_vol_pct = (vol / 100 / math.sqrt(252)) if not math.isnan(vol) else 0.012

    if not math.isnan(atr) and atr > 0 and nav > 0:
        atr_stop_pct = (atr * cfg.atr_multiplier) / nav
        stop_pct_primary = atr_stop_pct
        stop_basis = f"ATR({cfg.atr_periods})×{cfg.atr_multiplier}"
    else:
        stop_pct_primary = max(0.04, daily_vol_pct * 12)
        stop_basis = "12日波动率"

    stop_pct_primary = max(0.03, min(stop_pct_primary, 0.15))

    stop_losses = [
        StopLossLevel(
            label="技术止损（主）",
            nav=round(nav * (1 - stop_pct_primary), 4),
            pct_from_current=round(-stop_pct_primary * 100, 2),
            loss_amount=round(amount * stop_pct_primary, 2),
            trigger_reason=f"跌破 {stop_basis} 止损位，果断离场",
        ),
        StopLossLevel(
            label="心理止损（次）",
            nav=round(nav * (1 - stop_pct_primary * 1.5), 4),
            pct_from_current=round(-stop_pct_primary * 1.5 * 100, 2),
            loss_amount=round(amount * stop_pct_primary * 1.5, 2),
            trigger_reason="若主止损被穿且反弹无力，执行此位全清",
        ),
        StopLossLevel(
            label="熔断保本线",
            nav=round(nav * (1 + cfg.max_drawdown_threshold), 4),
            pct_from_current=round(cfg.max_drawdown_threshold * 100, 2),
            loss_amount=round(amount * abs(cfg.max_drawdown_threshold), 2),
            trigger_reason="触及组合最大回撤熔断线，强制清仓",
        ),
    ]

    # ── 6. 多级止盈 ──────────────────────────────────────────────
    take_profit_actions = ["减仓 1/3", "减仓 1/2", "全部止盈"]
    take_profits = []
    for i, r_mult in enumerate(cfg.take_profit_levels):
        tp_pct = stop_pct_primary * rr * r_mult
        take_profits.append(TakeProfitLevel(
            label=f"第{i+1}档止盈（{r_mult}R）",
            nav=round(nav * (1 + tp_pct), 4),
            pct_from_current=round(tp_pct * 100, 2),
            profit_amount=round(amount * tp_pct, 2),
            action=take_profit_actions[i] if i < len(take_profit_actions) else "视情况处理",
        ))

    # ── 7. 风险量化 ──────────────────────────────────────────────
    max_loss = round(amount * stop_pct_primary, 2)
    var_95 = _calc_var_95(vol, amount)

    if not math.isnan(sharpe) and not math.isnan(vol) and vol > 0:
        exp_annual_ret = round(sharpe * vol + cfg.risk_free_rate * 100, 2)
    else:
        exp_annual_ret = float("nan")

    # ── 8. 建议文本 & 执行方案 ──────────────────────────────────
    if signal in ("买入", "分批买入") and amount > 0:
        if tranches > 1:
            advice_text = (
                f"分 {tranches} 批建仓，每批 {per_tranche:,.0f} 元，"
                f"总仓位 {amount:,.0f} 元（{kelly*100:.1f}%），"
                f"止损 {stop_losses[0].nav}（{stop_losses[0].pct_from_current}%）"
            )
            execution_plan = (
                f"【分批建仓计划】\n"
                f"  第1批：立即买入 {per_tranche:,.0f} 元（约{per_tranche/nav:.1f}份）\n"
                f"  第2批：下跌 {stop_pct_primary*0.5*100:.1f}% 或触及 MA5 后买入\n"
                f"  第3批：下跌 {stop_pct_primary*100:.1f}% 或放量确认企稳后买入\n"
                f"  止损触发：任一批建仓后跌破 {stop_losses[0].nav}，全部止损\n"
                f"  止盈计划：第1档{take_profits[0].nav}({take_profits[0].pct_from_current}%)减仓1/3，"
                f"第2档{take_profits[1].nav}({take_profits[1].pct_from_current}%)减仓1/2，"
                f"第3档{take_profits[2].nav}({take_profits[2].pct_from_current}%)全部止盈"
            )
        else:
            advice_text = (
                f"一次性建仓 {amount:,.0f} 元（Kelly={kelly*100:.1f}%），"
                f"止损 {stop_losses[0].nav}，"
                f"第一目标 {take_profits[0].nav}"
            )
            execution_plan = (
                f"【一次性建仓计划】\n"
                f"  买入金额：{amount:,.0f} 元（约{shares:.1f}份）\n"
                f"  硬止损价：{stop_losses[0].nav}（{stop_losses[0].pct_from_current}%，"
                f"亏损上限 {max_loss:,.0f} 元）\n"
                f"  目标1（{take_profits[0].label}）：{take_profits[0].nav} → {take_profit_actions[0]}\n"
                f"  目标2（{take_profits[1].label}）：{take_profits[1].nav} → {take_profit_actions[1]}\n"
                f"  目标3（{take_profits[2].label}）：{take_profits[2].nav} → {take_profit_actions[2]}\n"
                f"  日度VaR(95%)：{var_95:,.0f} 元"
            )
    elif signal == "持有":
        advice_text = f"维持现有持仓，移动止损至 {stop_losses[0].nav}，关注 {take_profits[0].nav} 止盈"
        execution_plan = (
            f"【持仓管理】\n"
            f"  不新增仓位，定期复查（建议每周）\n"
            f"  上移止损至：{stop_losses[0].nav}（保护既有利润）\n"
            f"  止盈观察位：{take_profits[0].nav}（+{take_profits[0].pct_from_current}%）\n"
            f"  若突破 {take_profits[1].nav} 可考虑适量减持"
        )
    elif signal in ("减持", "卖出"):
        advice_text = "信号偏空，建议减持或止盈，控制风险优先"
        execution_plan = (
            f"【减持/止盈计划】\n"
            f"  建议先减仓至原仓位 50% 以下\n"
            f"  若净值继续下行跌破 {stop_losses[0].nav}，全部清仓\n"
            f"  保留少量仓位观察，避免踏空反弹"
        )
    else:
        advice_text = "信号不明朗，等待入场时机"
        execution_plan = "观察等待，不开仓"

    return PositionAdvice(
        fund_code=code, fund_name=name, signal=signal,
        kelly_fraction=round(kelly, 4),
        suggested_amount=amount,
        suggested_shares=shares,
        per_tranche_amount=per_tranche,
        tranches=tranches,
        stop_losses=stop_losses,
        take_profits=take_profits,
        max_loss_amount=max_loss,
        risk_reward_ratio=round(rr, 2),
        var_95=var_95,
        expected_annual_return=exp_annual_ret,
        fuse_triggered=False,
        fuse_reason="",
        advice_text=advice_text,
        execution_plan=execution_plan,
    )


def calc_portfolio_correlation(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """计算组合净值相关性矩阵 + 集中度 + 分散化评估"""
    nav_dict: Dict[str, pd.Series] = {}
    type_dict: Dict[str, str] = {}
    for r in results:
        if "error" not in r and "_df" in r:
            df = r["_df"].set_index("date")["nav"]
            nav_dict[r["code"]] = df
            type_dict[r["code"]] = r.get("type", "未知")

    if len(nav_dict) < 2:
        return {
            "matrix": {}, "avg_corr": float("nan"),
            "warning": "样本不足，无法计算相关性",
            "concentration_warning": "", "type_distribution": {},
        }

    ret_df = pd.DataFrame({
        code: s.pct_change() for code, s in nav_dict.items()
    }).dropna()

    corr = ret_df.corr().round(3)
    matrix = corr.to_dict()

    codes = list(nav_dict.keys())
    n = len(codes)
    total, cnt = 0.0, 0
    high_corr_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            v = corr.iloc[i, j]
            if not math.isnan(v):
                total += v
                cnt += 1
                if v > 0.85:
                    high_corr_pairs.append(f"{codes[i]}/{codes[j]}（{v:.2f}）")
    avg_corr = round(total / cnt, 3) if cnt > 0 else float("nan")

    from collections import Counter
    type_count = Counter(type_dict.values())
    type_dist = dict(type_count)

    conc_warnings = []
    for t, cnt_t in type_count.items():
        ratio = cnt_t / len(type_dict)
        if ratio > 0.5:
            conc_warnings.append(f"⚠️ {t}类基金占比 {ratio*100:.0f}%（>50%），集中度过高")

    if high_corr_pairs:
        conc_warnings.append(
            f"⚠️ 高相关基金对（r>0.85）：{', '.join(high_corr_pairs)}，建议减少其中一只"
        )

    if not math.isnan(avg_corr):
        if avg_corr > 0.80:
            warning = f"❌ 组合平均相关性 {avg_corr}（>0.80），高度同质化，分散效果差"
        elif avg_corr > 0.60:
            warning = f"⚠️ 组合平均相关性 {avg_corr}（0.60~0.80），分散化有限"
        elif avg_corr > 0.30:
            warning = f"✅ 组合平均相关性 {avg_corr}（0.30~0.60），分散化适中"
        else:
            warning = f"✅✅ 组合平均相关性 {avg_corr}（<0.30），分散化良好"
    else:
        warning = "无法评估"

    return {
        "matrix": matrix,
        "avg_corr": avg_corr,
        "warning": warning,
        "concentration_warning": "\n    ".join(conc_warnings) if conc_warnings else "无集中度风险",
        "type_distribution": type_dist,
        "high_corr_pairs": high_corr_pairs,
    }


def calc_portfolio_summary(
    positions: List[PositionAdvice],
    results: List[Dict[str, Any]],
    cfg: AgentConfig,
) -> Dict[str, Any]:
    """计算组合层面的综合风险摘要"""
    valid_pos = [p for p in positions if not p.fuse_triggered and p.suggested_amount > 0]
    if not valid_pos:
        return {}

    total_invest = sum(p.suggested_amount for p in valid_pos)
    total_var = sum(p.var_95 for p in valid_pos)
    total_max_loss = sum(p.max_loss_amount for p in valid_pos)
    invest_ratio = round(total_invest / cfg.total_capital * 100, 1)

    exp_rets = []
    for p in valid_pos:
        r = next((x for x in results if x.get("code") == p.fund_code), {})
        er = r.get("expected_annual_return") if r else None
        if er and not math.isnan(er):
            exp_rets.append((er, p.suggested_amount))
    if exp_rets:
        total_w = sum(w for _, w in exp_rets)
        portfolio_exp_ret = round(sum(e * w for e, w in exp_rets) / total_w, 2)
    else:
        portfolio_exp_ret = float("nan")

    return {
        "total_invest": total_invest,
        "cash_reserved": round(cfg.total_capital - total_invest, 2),
        "invest_ratio_pct": invest_ratio,
        "portfolio_var_95_daily": total_var,
        "portfolio_max_loss": total_max_loss,
        "max_loss_ratio_pct": round(total_max_loss / cfg.total_capital * 100, 2),
        "portfolio_exp_annual_ret": portfolio_exp_ret,
        "fund_count": len(valid_pos),
    }


# ══════════════════════════════════════════════════════════════════
#  AI 决策层（千问 DashScope OpenAI 兼容模式）
# ══════════════════════════════════════════════════════════════════

AGENT_SYSTEM_PROMPT = """你是一位拥有15年经验的中国公募基金量化投资顾问，精通技术分析与基本面结合研判。
你将接收标准化的技术指标数据，输出专业的结构化投资决策 JSON。

核心原则：
1. 只输出纯 JSON，不加 markdown 代码块或任何解释文字
2. JSON 结构严格遵循给定格式，字段类型不得改变
3. 综合分析维度：趋势（均线排列方向+斜率）、动量（RSI/MACD 强弱）、
   波动估值（布林带位置+带宽）、回踩信号质量、风险收益特征
4. 债券型基金：采用更保守评分（信号权重降低，风险等级上调 1 级）
5. 信号一致性原则：当均线/RSI/MACD 三者一致时，置信度应明显提升
6. 风险等级量化定义：
   1=年化波动率<5%（货币/超短债）
   2=年化波动率5-10%（纯债/短债）
   3=年化波动率10-20%（混合/偏债）
   4=年化波动率20-35%（偏股/行业主题）
   5=年化波动率>35%（杠杆/商品/海外）
7. 评分标准（-5到+5）：
   ≥+4 强烈买入（多项指标共振）
   +2~+3 买入（多数指标偏多）
   +1 分批布局（信号初现）
   0 持有/观察（信号中性）
   -1~-2 谨慎/减持
   ≤-3 卖出/止损
"""

AGENT_USER_TEMPLATE = """请对以下基金进行全面技术分析，给出专业投资决策：

═══ 基金基本信息 ═══
基金名称：{name}（{code}）
基金类型：{fund_type}
最新净值：{nav}（{date}）
今日估算涨幅：{gszzl}

═══ 趋势与均线 ═══
均线排列趋势：{trend}
MA5={ma5}  MA20={ma20}  MA60={ma60}
均线斜率判断：当前净值{nav}，偏离MA20 {ma20_dev}%

═══ 动量指标 ═══
RSI(14)：{rsi}  （>70超买，<30超卖）
MACD 状态：{macd_cross}  DIF={macd_dif}  DEA={macd_dea}  HIST={macd_hist}
综合动量评分：{momentum}/100

═══ 波动与布林带 ═══
布林带位置：{boll_pos}
布林带宽度：{boll_bw}%（带宽扩张=波动加剧）
年化波动率：{vol}%
夏普比率：{sharpe}（越高风险调整收益越好）

═══ 回踩与支撑 ═══
回踩信号综合：{pullback_summary}（得分 {pb_score}/10）
技术细节：{pb_details}

═══ 风险与回撤 ═══
当前回撤：{cur_dd}%（距近期高点）
历史最大回撤：{max_dd}%
回撤恢复状态：{dd_recovery}

═══ 收益表现 ═══
近1周：{r1w}%  近1月：{r1m}%
近3月：{r3m}%  近6月：{r6m}%
近1年：{r1y}%

请输出如下 JSON（仅输出 JSON，不含任何其他文字）：
{{
  "ai_signal": "买入|分批买入|持有|观察|减持|卖出",
  "ai_score": 整数(-5到5),
  "confidence": 0.0到1.0之间的浮点数,
  "risk_level": 1到5的整数,
  "signal_consistency": "多空一致|偏多|偏空|分歧",
  "trend_strength": "强势上涨|温和上涨|横盘整理|温和下跌|加速下跌",
  "key_factors": ["关键因素1", "关键因素2", "关键因素3"],
  "catalyst": "触发信号强化的潜在催化剂（1句）",
  "short_term_view": "未来1-4周展望（2-3句，含目标位判断）",
  "medium_term_view": "未来1-3月中期看法（1-2句）",
  "risk_warning": "最主要的风险提示（1-2句，须具体）",
  "entry_timing": "最佳入场时机描述（如：突破MA20后确认，或逢低至布林下轨）"
}}"""


def _call_ai(prompt: str, cfg: AgentConfig) -> Dict[str, Any]:
    """
    调用千问 API（DashScope OpenAI 兼容模式）
    端点：{base_url}/chat/completions
    """
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "max_tokens": 2000,
        "temperature": 0.1,
        # 千问支持 response_format 强制 JSON 输出，可减少解析失败
        "response_format": {"type": "json_object"},
    }

    # ── 关键修复：正确拼接 OpenAI 兼容端点 ──────────────────────
    url = cfg.base_url.rstrip("/") + "/chat/completions"

    resp = requests.post(url, headers=headers, json=payload, timeout=cfg.ai_timeout)

    # 友好的错误提示
    if resp.status_code == 401:
        raise ValueError("API Key 无效或已过期，请检查 AgentConfig.api_key")
    elif resp.status_code == 404:
        raise ValueError(
            f"接口地址 404，请检查 base_url 配置。\n"
            f"  当前：{url}\n"
            f"  国际站应为：https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions\n"
            f"  国内站应为：https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        )
    elif resp.status_code == 400:
        raise ValueError(f"请求参数错误（400）：{resp.text[:300]}")

    resp.raise_for_status()

    raw = resp.json()

    # ── 解析响应 ─────────────────────────────────────────────────
    choices = raw.get("choices") or []
    if not choices:
        raise ValueError(f"API 返回无 choices 字段: {raw}")

    message = choices[0].get("message", {})
    content = (message.get("content") or "").strip()

    # 兼容思考模型（reasoning_content）
    if not content:
        reasoning = message.get("reasoning_content") or ""
        start = reasoning.rfind("{")
        end   = reasoning.rfind("}")
        if start != -1 and end != -1 and end > start:
            content = reasoning[start:end + 1]
        else:
            raise ValueError("content 与 reasoning_content 均无法提取 JSON")

    # 清理意外的 markdown 包裹（启用 json_object 模式后通常不会出现）
    if content.startswith("```json"):
        content = content[7:]
    elif content.startswith("```"):
        content = content[3:]
    if content.endswith("```"):
        content = content[:-3]
    content = content.strip()

    return json.loads(content)


def get_ai_decision(result: Dict[str, Any], cfg: AgentConfig) -> Dict[str, Any]:
    """为单只基金获取 AI 决策"""
    if not cfg.api_key or cfg.api_key.startswith("sk-your"):
        return {"error": "未配置有效 API Key，请在 AgentConfig 中填写真实 api_key"}

    r = result
    rt = r.get("realtime", {})
    gszzl = rt.get("gszzl", float("nan"))
    gszzl_str = f"{gszzl:+.2f}%" if not (isinstance(gszzl, float) and math.isnan(gszzl)) else "—"

    def _fmt(v: Any, decimals: int = 2) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.{decimals}f}"
        return str(v)

    ma20 = r["ma"].get("ma20") or r["latest_nav"]
    ma20_dev = round((r["latest_nav"] - ma20) / ma20 * 100, 2) if ma20 else 0

    pb = r["pullback"]
    pb_details = f"近MA {pb.get('near_ma', '—')}，偏离 {pb.get('current_deviation', '—')}%"

    cur_dd = r["drawdown"]["current_drawdown"]
    max_dd = r["drawdown"]["max_drawdown"]
    if cur_dd == 0:
        dd_recovery = "处于历史高点附近"
    elif max_dd != 0:
        recovery_pct = round((1 - abs(cur_dd) / abs(max_dd)) * 100, 1)
        dd_recovery = f"已从最大回撤恢复 {recovery_pct}%"
    else:
        dd_recovery = "—"

    prompt = AGENT_USER_TEMPLATE.format(
        name=r["name"], code=r["code"], fund_type=r["type"],
        nav=r["latest_nav"], date=r["latest_date"], gszzl=gszzl_str,
        trend=r["ma"]["trend"],
        ma5=_fmt(r["ma"]["ma5"]), ma20=_fmt(r["ma"]["ma20"]),
        ma60=_fmt(r["ma"]["ma60"]), ma20_dev=_fmt(ma20_dev),
        rsi=_fmt(r["rsi"]),
        macd_cross=r["macd"]["cross"],
        macd_dif=_fmt(r["macd"].get("dif")),
        macd_dea=_fmt(r["macd"].get("dea")),
        macd_hist=_fmt(r["macd"].get("hist")),
        boll_pos=r["bollinger"]["position"],
        boll_bw=_fmt(r["bollinger"]["band_width"]),
        pullback_summary=r["pullback"]["summary"],
        pb_score=r["pullback"]["pullback_score"],
        pb_details=pb_details,
        cur_dd=_fmt(r["drawdown"]["current_drawdown"]),
        max_dd=_fmt(r["drawdown"]["max_drawdown"]),
        dd_recovery=dd_recovery,
        vol=_fmt(r.get("volatility")), sharpe=_fmt(r.get("sharpe")),
        momentum=r["momentum"],
        r1w=_fmt(r["returns"].get("1w")), r1m=_fmt(r["returns"].get("1m")),
        r3m=_fmt(r["returns"].get("3m")), r6m=_fmt(r["returns"].get("6m")),
        r1y=_fmt(r["returns"].get("1y")),
    )

    try:
        return _call_ai(prompt, cfg)
    except requests.exceptions.Timeout:
        return {"error": f"AI 请求超时（>{cfg.ai_timeout}s），可增大 AgentConfig.ai_timeout"}
    except requests.exceptions.ConnectionError as e:
        return {"error": f"网络连接失败：{e}"}
    except json.JSONDecodeError as e:
        return {"error": f"AI 返回 JSON 格式错误: {e}"}
    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": str(e)}


# ══════════════════════════════════════════════════════════════════
#  专业报告输出
# ══════════════════════════════════════════════════════════════════

_SIGNAL_COLOR = {
    "买入": "🟢", "分批买入": "🔵", "持有": "⚪",
    "观察": "🟡", "减持": "🟠", "卖出": "🔴",
}
_LEVEL_BAR = {1: "▪︎○○○○", 2: "▪︎▪︎○○○", 3: "▪︎▪︎▪︎○○", 4: "▪︎▪︎▪︎▪︎○", 5: "▪︎▪︎▪︎▪︎▪︎"}


def _banner(text: str, width: int = 72, char: str = "═") -> str:
    pad = max(0, width - len(text) - 4)
    left = pad // 2
    right = pad - left
    return f"{char * left}  {text}  {char * right}"


def print_agent_report(
    results: List[Dict[str, Any]],
    positions: List[PositionAdvice],
    corr: Dict[str, Any],
    portfolio_summary: Dict[str, Any],
    cfg: AgentConfig,
) -> None:
    """输出完整的专业量化分析报告"""
    pos_map = {p.fund_code: p for p in positions}
    W = 72

    print("\n" + _banner(f"Trading Agent 专业分析报告  {datetime.now().strftime('%Y-%m-%d %H:%M')}", W))
    half_k = "半Kelly（更保守）" if cfg.use_half_kelly else "全Kelly"
    print(f"  模型：{cfg.model}  |  基金：{len(results)} 只  |  仓位策略：{half_k}")
    print(f"  总资金：¥{cfg.total_capital:,.0f}  |  单仓上限：{cfg.max_single_position_pct*100:.0f}%"
          f"  |  熔断线：{cfg.max_drawdown_threshold*100:.0f}%")
    print("═" * W)

    for r in results:
        if "error" in r:
            print(f"\n  ⚠️  {r['code']} {r.get('name', '')}  数据异常：{r['error']}")
            continue

        pos = pos_map.get(r["code"])
        ai  = r.get("ai_decision", {})
        rt  = r.get("realtime", {})

        q_sig  = r["signal"]["signal"]
        ai_sig = ai.get("ai_signal", "—") if "error" not in ai else "获取失败"
        q_icon = _SIGNAL_COLOR.get(q_sig, "⚫")
        ai_icon = _SIGNAL_COLOR.get(ai_sig, "⚫")

        print(f"\n{'─' * W}")
        print(f"  ■ {r['name']}（{r['code']}）  类型：{r['type']}")
        print(f"    量化信号 {q_icon}{q_sig}  │  AI信号 {ai_icon}{ai_sig}"
              f"  │  净值：{r['latest_nav']}（{r['latest_date']}）")

        if rt and rt.get("gszzl") is not None and not math.isnan(rt["gszzl"]):
            gszzl = rt["gszzl"]
            tag = "盘中实时" if rt.get("is_trading") else "盘后参考"
            icon = "📈" if gszzl > 0 else "📉" if gszzl < 0 else "➡️"
            print(f"    今日估算 {rt.get('gsz', '—')} {icon} {gszzl:+.2f}%（{tag} {rt.get('gztime', '')}）")

        ret = r["returns"]
        def _rstr(v):
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return "  —  "
            icon = "▲" if v > 0 else "▼" if v < 0 else "─"
            return f"{icon}{abs(v):.2f}%"

        print(f"\n  【收益表现】")
        print(f"    近1周 {_rstr(ret.get('1w'))}  近1月 {_rstr(ret.get('1m'))}"
              f"  近3月 {_rstr(ret.get('3m'))}  近6月 {_rstr(ret.get('6m'))}"
              f"  近1年 {_rstr(ret.get('1y'))}")

        ma   = r["ma"]
        boll = r["bollinger"]
        rsi  = r["rsi"]
        macd = r["macd"]
        pb   = r["pullback"]
        dd   = r["drawdown"]
        vol  = r.get("volatility")
        sharpe = r.get("sharpe")
        momentum = r["momentum"]

        def _fv(v, fmt=".1f"):
            return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:{fmt}}"

        rsi_tag = ""
        if not math.isnan(rsi):
            rsi_tag = "超买⚠️" if rsi > 70 else ("超卖💡" if rsi < 30 else "中性")

        print(f"\n  【技术指标】")
        print(f"    均线排列：{ma['trend']}"
              f"    MA5={_fv(ma['ma5'], '.4f')}  MA20={_fv(ma['ma20'], '.4f')}  MA60={_fv(ma['ma60'], '.4f')}")
        print(f"    RSI(14)：{_fv(rsi, '.1f')} {rsi_tag}"
              f"    MACD：{macd['cross']}（DIF={_fv(macd.get('dif'), '.4f')}，HIST={_fv(macd.get('hist'), '.5f')}）")
        print(f"    布林带：{boll['position']}  带宽：{_fv(boll.get('band_width'), '.1f')}%")
        print(f"    动量评分：{momentum}/100"
              f"    年化波动率：{_fv(vol, '.1f')}%    夏普比率：{_fv(sharpe, '.2f')}")
        print(f"    回踩信号：{pb['summary']}（得分 {pb['pullback_score']}/10）")

        print(f"\n  【风险回撤】")
        dd_bar = "█" * min(int(abs(dd['current_drawdown']) / 2), 15)
        print(f"    当前回撤：{dd['current_drawdown']:+.2f}%  {dd_bar}")
        print(f"    历史最大回撤：{dd['max_drawdown']:.2f}%"
              f"    （当前回撤占历史最大 {abs(dd['current_drawdown'])/max(abs(dd['max_drawdown']),0.001)*100:.1f}%）")

        if ai and "error" not in ai:
            conf_pct = int(ai.get("confidence", 0) * 100)
            risk_lv  = ai.get("risk_level", "—")
            risk_bar = _LEVEL_BAR.get(risk_lv, "—")
            consistency  = ai.get("signal_consistency", "—")
            trend_str    = ai.get("trend_strength", "—")
            factors      = ai.get("key_factors", [])
            catalyst     = ai.get("catalyst", "")
            view_st      = ai.get("short_term_view", "")
            view_mt      = ai.get("medium_term_view", "")
            risk_warn    = ai.get("risk_warning", "")
            entry_timing = ai.get("entry_timing", "")

            print(f"\n  【AI 研判】  置信度：{conf_pct}%  │  风险等级：{risk_lv}/5 {risk_bar}")
            print(f"    信号一致性：{consistency}  │  趋势强度：{trend_str}")
            if factors:
                print(f"    关键驱动因素：")
                for i, f_item in enumerate(factors, 1):
                    print(f"      {i}. {f_item}")
            if catalyst:
                print(f"    潜在催化剂：{catalyst}")
            if view_st:
                print(f"    短期展望（1-4周）：{view_st}")
            if view_mt:
                print(f"    中期展望（1-3月）：{view_mt}")
            if entry_timing:
                print(f"    最佳入场时机：{entry_timing}")
            if risk_warn:
                print(f"    ⚠️ 风险提示：{risk_warn}")
        elif ai.get("error"):
            print(f"\n  【AI 研判】  ❌ 获取失败：{ai['error']}")

        if pos:
            print(f"\n  【仓位建议】")
            if pos.fuse_triggered:
                print(f"    ⛔ {pos.advice_text}")
                print(f"    执行方案：{pos.execution_plan}")
            else:
                kelly_full_pct = pos.kelly_fraction / 0.5 * 100 if cfg.use_half_kelly else pos.kelly_fraction * 100
                print(f"    Kelly仓位：{pos.kelly_fraction*100:.1f}%"
                      f"（全Kelly估算 {kelly_full_pct:.1f}%，取{'半' if cfg.use_half_kelly else '全'}Kelly）")
                print(f"    建议投入：¥{pos.suggested_amount:,.0f}"
                      f"（{pos.kelly_fraction*100:.1f}% 仓位，约 {pos.suggested_shares:.1f} 份）")
                if pos.tranches > 1:
                    print(f"    分 {pos.tranches} 批建仓，每批 ¥{pos.per_tranche_amount:,.0f}")
                print(f"    盈亏比：1:{pos.risk_reward_ratio}"
                      f"    日VaR(95%)：¥{pos.var_95:,.0f}")
                if pos.expected_annual_return and not math.isnan(pos.expected_annual_return):
                    print(f"    预期年化收益（历史外推）：{pos.expected_annual_return:.1f}%")

                print(f"\n    止损计划：")
                for sl in pos.stop_losses:
                    print(f"      [{sl.label}]  净值 {sl.nav}（{sl.pct_from_current}%）"
                          f"  → 亏损 ¥{sl.loss_amount:,.0f}  ∵ {sl.trigger_reason}")

                print(f"\n    止盈计划：")
                for tp in pos.take_profits:
                    print(f"      [{tp.label}]  净值 {tp.nav}（+{tp.pct_from_current}%）"
                          f"  → 利润 ¥{tp.profit_amount:,.0f}  操作：{tp.action}")

                print(f"\n    执行方案：")
                for line in pos.execution_plan.split("\n"):
                    print(f"    {line}")

        danger_alerts = [(lv, msg) for lv, msg in r["alerts"] if lv != "ok"]
        if danger_alerts:
            icons = {"danger": "🔴", "warning": "🟡", "caution": "🟠", "info": "🔵"}
            print(f"\n  【预警信息】")
            for lv, msg in danger_alerts:
                print(f"    {icons.get(lv, '•')} {msg}")

    print(f"\n{'═' * W}")
    print(_banner("组合风险管理总结", W))

    ps = portfolio_summary
    if ps:
        print(f"\n  ┌─ 仓位配置 ─────────────────────────────────────")
        print(f"  │  建议总投入：¥{ps.get('total_invest', 0):,.0f}"
              f"  （占总资金 {ps.get('invest_ratio_pct', 0):.1f}%）")
        print(f"  │  保留现金：¥{ps.get('cash_reserved', 0):,.0f}"
              f"（应对市场波动 / 加仓机会）")
        print(f"  │  持仓基金数：{ps.get('fund_count', 0)} 只")
        print(f"  ├─ 风险量化 ─────────────────────────────────────")
        print(f"  │  组合日VaR(95%)：¥{ps.get('portfolio_var_95_daily', 0):,.0f}")
        print(f"  │  最大单日预期亏损（VaR）占总资金："
              f"{ps.get('portfolio_var_95_daily', 0)/cfg.total_capital*100:.2f}%")
        print(f"  │  极端情况最大亏损（止损）：¥{ps.get('portfolio_max_loss', 0):,.0f}"
              f"（{ps.get('max_loss_ratio_pct', 0):.1f}%）")
        if ps.get("portfolio_exp_annual_ret") and not math.isnan(ps["portfolio_exp_annual_ret"]):
            print(f"  │  加权预期年化收益：{ps['portfolio_exp_annual_ret']:.1f}%（历史外推，仅供参考）")
        print(f"  └────────────────────────────────────────────────")

    print(f"\n  ┌─ 相关性分析 ─────────────────────────────────────")
    print(f"  │  {corr['warning']}")
    if corr.get("type_distribution"):
        dist_str = "  ".join(f"{k}×{v}" for k, v in corr["type_distribution"].items())
        print(f"  │  基金类型分布：{dist_str}")
    print(f"  │  集中度评估：{corr.get('concentration_warning', '—')}")
    print(f"  └────────────────────────────────────────────────")

    signal_groups = {
        "🟢 买入":    [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "买入"],
        "🔵 分批买入": [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "分批买入"],
        "⚪ 持有":    [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "持有"],
        "🟡 观察":    [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "观察"],
        "🟠 减持":    [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "减持"],
        "🔴 卖出":    [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "卖出"],
        "⛔ 熔断":    [p.fund_name for p in positions if p.fuse_triggered],
    }
    print(f"\n  信号汇总：")
    for label, names in signal_groups.items():
        if names:
            print(f"    {label}：{'、'.join(names)}")

    total_invest = ps.get("total_invest", 0) if ps else 0
    print(f"\n  本次策略建议总投入：¥{total_invest:,.0f}"
          f"  （{total_invest/cfg.total_capital*100:.1f}% 仓位）")
    print("═" * W + "\n")


# ══════════════════════════════════════════════════════════════════
#  JSON 导出（供 Artifact 看板消费）
# ══════════════════════════════════════════════════════════════════

def _safe(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, dict):
        return {k: _safe(vv) for k, vv in v.items()}
    if isinstance(v, list):
        return [_safe(i) for i in v]
    return v


def export_dashboard_json(
    results: List[Dict[str, Any]],
    positions: List[PositionAdvice],
    portfolio_corr: Dict[str, Any],
    portfolio_summary: Dict[str, Any],
    cfg: AgentConfig,
    filename: str = "dashboard_data.json",
) -> Dict[str, Any]:
    """生成供 Artifact 看板使用的完整 JSON 数据"""
    pos_map = {p.fund_code: p for p in positions}

    funds_out = []
    for r in results:
        if "error" in r:
            funds_out.append({"code": r["code"], "name": r.get("name", ""), "error": r["error"]})
            continue

        pos = pos_map.get(r["code"])
        rt  = r.get("realtime", {})

        pos_dict = None
        if pos:
            pos_dict = _safe({
                "fund_code": pos.fund_code,
                "fund_name": pos.fund_name,
                "signal": pos.signal,
                "kelly_fraction": pos.kelly_fraction,
                "suggested_amount": pos.suggested_amount,
                "suggested_shares": pos.suggested_shares,
                "per_tranche_amount": pos.per_tranche_amount,
                "tranches": pos.tranches,
                "stop_losses": [asdict(sl) for sl in pos.stop_losses],
                "take_profits": [asdict(tp) for tp in pos.take_profits],
                "max_loss_amount": pos.max_loss_amount,
                "risk_reward_ratio": pos.risk_reward_ratio,
                "var_95": pos.var_95,
                "expected_annual_return": pos.expected_annual_return,
                "fuse_triggered": pos.fuse_triggered,
                "fuse_reason": pos.fuse_reason,
                "advice_text": pos.advice_text,
                "execution_plan": pos.execution_plan,
            })

        funds_out.append(_safe({
            "code": r["code"],
            "name": r["name"],
            "type": r["type"],
            "latest_nav": r["latest_nav"],
            "latest_date": r["latest_date"],
            "realtime": {
                "gsz": rt.get("gsz"), "gszzl": rt.get("gszzl"),
                "gztime": rt.get("gztime", ""),
                "is_trading": rt.get("is_trading", False),
            },
            "returns": r["returns"],
            "indicators": {
                "rsi":       r["rsi"],
                "macd":      r["macd"]["cross"],
                "macd_dif":  r["macd"].get("dif"),
                "macd_dea":  r["macd"].get("dea"),
                "macd_hist": r["macd"].get("hist"),
                "boll_pos":  r["bollinger"]["position"],
                "boll_bw":   r["bollinger"]["band_width"],
                "ma_trend":  r["ma"]["trend"],
                "ma5":       r["ma"]["ma5"],
                "ma20":      r["ma"]["ma20"],
                "ma60":      r["ma"]["ma60"],
            },
            "risk": {
                "max_drawdown":     r["drawdown"]["max_drawdown"],
                "current_drawdown": r["drawdown"]["current_drawdown"],
                "volatility":       r.get("volatility"),
                "sharpe":           r.get("sharpe"),
                "momentum":         r["momentum"],
            },
            "pullback": {
                "score":    r["pullback"]["pullback_score"],
                "summary":  r["pullback"]["summary"],
                "near_ma":  r["pullback"]["near_ma"],
                "deviation": r["pullback"]["current_deviation"],
            },
            "quant_signal": {
                "signal":  r["signal"]["signal"],
                "score":   r["signal"]["score"],
                "reasons": r["signal"]["reasons"],
            },
            "ai_decision": r.get("ai_decision", {}),
            "position":    pos_dict,
            "alerts":      r["alerts"],
        }))

    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "model":                   cfg.model,
            "base_url":                cfg.base_url,
            "use_half_kelly":          cfg.use_half_kelly,
            "max_single_position_pct": cfg.max_single_position_pct,
            "max_drawdown_threshold":  cfg.max_drawdown_threshold,
        },
        "funds": funds_out,
        "portfolio": _safe({
            "summary":               portfolio_summary,
            "avg_correlation":       portfolio_corr["avg_corr"],
            "correlation_warning":   portfolio_corr["warning"],
            "concentration_warning": portfolio_corr.get("concentration_warning", ""),
            "type_distribution":     portfolio_corr.get("type_distribution", {}),
            "high_corr_pairs":       portfolio_corr.get("high_corr_pairs", []),
            "correlation_matrix":    portfolio_corr["matrix"],
        }),
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ 看板数据已导出：{filename}")
    return output


# ══════════════════════════════════════════════════════════════════
#  主入口
# ══════════════════════════════════════════════════════════════════

def run_with_agent(
    cfg: AgentConfig,
    fund_codes: Optional[List[str]] = None,
    export_json: bool = True,
    json_file: str = "dashboard_data.json",
) -> List[Dict[str, Any]]:
    """
    完整运行入口：数据采集 → 量化分析 → AI 决策 → 风险管理 → 报告 → JSON 导出

    Args:
        cfg:         AgentConfig 配置
        fund_codes:  指定基金代码列表，None = 全部
        export_json: 是否导出看板 JSON
        json_file:   JSON 文件名
    """
    targets = [f for f in FUND_LIST if f["code"] in fund_codes] if fund_codes else FUND_LIST
    session = create_session(proxy=cfg.proxy)

    print(f"\n🤖 Trading Agent v2.1 启动  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"   模型：{cfg.model}  |  基金：{len(targets)} 只"
          f"  |  仓位策略：{'半Kelly' if cfg.use_half_kelly else '全Kelly'}")
    print(f"   API 端点：{cfg.base_url.rstrip('/')}/chat/completions")
    if not cfg.api_key or cfg.api_key.startswith("sk-your"):
        print("   ⚠️  未配置有效 API Key，将跳过 AI 决策步骤")
    print()

    try:
        # 1. 实时估值
        print("⚡ 抓取实时估值...")
        rt_map = fetch_realtime_batch([f["code"] for f in targets], session)

        # 2. 量化分析
        print("📊 量化分析中...")
        results = [
            analyze_fund(f, session=session, realtime=rt_map.get(f["code"], {}))
            for f in targets
        ]
        print()

        # 3. AI 决策（并发）
        if cfg.api_key and not cfg.api_key.startswith("sk-your"):
            print("🧠 AI 决策推理中（千问模型）...")
            from concurrent.futures import ThreadPoolExecutor, as_completed
            ai_map: Dict[str, Any] = {}
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {
                    pool.submit(get_ai_decision, r, cfg): r["code"]
                    for r in results if "error" not in r
                }
                for fut in as_completed(futures):
                    code = futures[fut]
                    try:
                        ai_res = fut.result()
                    except Exception as e:
                        ai_res = {"error": str(e)}
                    ai_map[code] = ai_res
                    status = "✅" if "error" not in ai_res else "❌"
                    sig = ai_res.get("ai_signal", ai_res.get("error", ""))
                    conf = (
                        f"（置信度{int(ai_res.get('confidence', 0)*100)}%）"
                        if "confidence" in ai_res else ""
                    )
                    print(f"  {status} {code} → {sig}{conf}")

            for r in results:
                if r.get("code") in ai_map:
                    r["ai_decision"] = ai_map[r["code"]]
            print()

        # 4. 风险管理 & 仓位
        print("⚖️  风险管理计算...")
        positions = []
        for r in results:
            if "error" not in r:
                pos = calc_position_advice(r, cfg)
                positions.append(pos)
                fuse_tag = "🔴 熔断" if pos.fuse_triggered else f"Kelly={pos.kelly_fraction*100:.1f}%"
                sl_nav = pos.stop_losses[0].nav if pos.stop_losses else "—"
                print(f"  {r['code']} {r['name']:<20}"
                      f"  {pos.signal:<6}  {fuse_tag:<12}"
                      f"  建议¥{pos.suggested_amount:,.0f}"
                      f"  止损{sl_nav}"
                      f"  盈亏比1:{pos.risk_reward_ratio}")

        # 5. 组合分析
        print("\n📐 计算组合相关性与风险...")
        corr = calc_portfolio_correlation(results)
        portfolio_summary = calc_portfolio_summary(positions, results, cfg)
        print(f"  相关性评估：{corr['warning']}")
        if portfolio_summary:
            ps = portfolio_summary
            print(f"  建议投入 ¥{ps['total_invest']:,.0f}"
                  f"（{ps['invest_ratio_pct']:.1f}%仓位）"
                  f"  组合VaR(95%) ¥{ps['portfolio_var_95_daily']:,.0f}/日"
                  f"  最大亏损 ¥{ps['portfolio_max_loss']:,.0f}")

        # 6. 完整报告
        print_agent_report(results, positions, corr, portfolio_summary, cfg)

        # 7. JSON 导出
        if export_json:
            export_dashboard_json(results, positions, corr, portfolio_summary, cfg, json_file)

        return results

    finally:
        session.close()


# ── 直接运行入口 ──────────────────────────────────────────────────

# ─────────────────────────── PyQt5 GUI ───────────────────────────
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QLineEdit, QPushButton, QTextEdit, QTableWidget,
        QTableWidgetItem, QHeaderView, QMessageBox, QProgressBar
    )
    from PyQt5.QtCore import QThread, pyqtSignal, Qt
    from PyQt5.QtGui import QFont, QColor

    HAS_PYQT = True
except ImportError:
    HAS_PYQT = False

if HAS_PYQT:

    class AnalyzeWorker(QThread):
        progress = pyqtSignal(str)
        finished = pyqtSignal(list)
        error = pyqtSignal(str)

        def __init__(self, fund_items, cfg):
            super().__init__()
            self.fund_items = fund_items
            self.cfg = cfg

        def run(self):
            try:
                session = create_session(proxy=self.cfg.proxy)
                results = []
                for item in self.fund_items:
                    code = item["code"]
                    amount = item["amount"]
                    profit = item["profit"]

                    self.progress.emit(f"正在获取 {code} 基本信息...")

                    # ★ 关键修改：先获取基金信息（支持不在 FUND_LIST 中的代码）
                    fund_info = fetch_fund_info(code, session)

                    self.progress.emit(f"正在获取 {fund_info['name']} 历史数据...")

                    rt_map = fetch_realtime_batch([code], session)
                    result = analyze_fund(fund_info, session=session, realtime=rt_map.get(code, {}))

                    if "error" in result:
                        self.progress.emit(f"⚠️ {code} 分析失败: {result['error']}")
                        continue
                    #加入AI分析
                    if self.cfg.api_key and not self.cfg.api_key.startswith("sk-your"):
                        self.progress.emit(f"🧠 正在调用 AI 分析 {fund_info['name']}...")
                        ai_decision = get_ai_decision(result, self.cfg)
                        result["ai_decision"] = ai_decision
                        if "error" not in ai_decision:
                            self.progress.emit(
                                f"✅ AI信号: {ai_decision.get('ai_signal', '—')} "
                                f"(置信度 {int(ai_decision.get('confidence', 0) * 100)}%)"
                            )
                        else:
                            self.progress.emit(f"⚠️ AI分析失败: {ai_decision['error']}")
                    # 注入用户持仓数据
                    result["user_amount"] = amount
                    result["user_profit"] = profit

                    # 计算仓位建议 (使用用户输入金额覆盖默认总资金计算)
                    temp_cfg = AgentConfig(
                        api_key=self.cfg.api_key,
                        base_url=self.cfg.base_url,
                        model=self.cfg.model,
                        total_capital=amount if amount > 0 else self.cfg.total_capital,
                        use_half_kelly=self.cfg.use_half_kelly
                    )
                    pos = calc_position_advice(result, temp_cfg)
                    result["position_advice"] = pos

                    results.append(result)
                    self.progress.emit(f"✅ {fund_info['name']} 分析完成")

                self.finished.emit(results)
            except Exception as e:
                self.error.emit(str(e))


    class FundMonitorWindow(QMainWindow):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.worker = None
            self.init_ui()

        def init_ui(self):
            self.setWindowTitle("🤖 基金量化分析助手 v2.1")
            self.resize(1100, 750)

            # 主布局
            main_widget = QWidget()
            self.setCentralWidget(main_widget)
            main_layout = QHBoxLayout(main_widget)

            # ── 左侧输入面板 ──
            left_panel = QWidget()
            left_layout = QVBoxLayout(left_panel)

            input_group = QWidget()
            input_layout = QVBoxLayout(input_group)

            input_layout.addWidget(QLabel("基金代码:"))
            self.code_input = QLineEdit()
            self.code_input.setPlaceholderText("例如: 008706")
            input_layout.addWidget(self.code_input)

            input_layout.addWidget(QLabel("持仓金额(元):"))
            self.amount_input = QLineEdit()
            self.amount_input.setPlaceholderText("0 表示未持仓")
            input_layout.addWidget(self.amount_input)

            input_layout.addWidget(QLabel("持仓收益(元):"))
            self.profit_input = QLineEdit()
            self.profit_input.setPlaceholderText("正数为盈利，负数为亏损")
            input_layout.addWidget(self.profit_input)

            self.add_btn = QPushButton("➕ 添加到监控池")
            self.add_btn.clicked.connect(self.add_fund)
            input_layout.addWidget(self.add_btn)

            left_layout.addWidget(input_group)

            # 监控池列表
            left_layout.addWidget(QLabel("监控池:"))
            self.fund_table = QTableWidget(0, 3)
            self.fund_table.setHorizontalHeaderLabels(["基金代码", "持仓金额", "持仓收益"])
            self.fund_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            left_layout.addWidget(self.fund_table)

            self.del_btn = QPushButton("🗑️ 删除选中")
            self.del_btn.clicked.connect(self.del_fund)
            left_layout.addWidget(self.del_btn)

            self.analyze_btn = QPushButton("🚀 开始量化分析")
            self.analyze_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
            self.analyze_btn.clicked.connect(self.start_analysis)
            left_layout.addWidget(self.analyze_btn)

            left_panel.setFixedWidth(300)
            main_layout.addWidget(left_panel)

            # ── 右侧输出面板 ──
            right_panel = QWidget()
            right_layout = QVBoxLayout(right_panel)

            self.status_label = QLabel("等待分析...")
            right_layout.addWidget(self.status_label)

            self.result_text = QTextEdit()
            self.result_text.setReadOnly(True)
            self.result_text.setFont(QFont("Consolas", 10))
            right_layout.addWidget(self.result_text)

            main_layout.addWidget(right_panel)

        def add_fund(self):
            code = self.code_input.text().strip()
            amount = self.amount_input.text().strip() or "0"
            profit = self.profit_input.text().strip() or "0"

            if not code or not code.isdigit():
                QMessageBox.warning(self, "输入错误", "请输入正确的6位基金代码！")
                return

            row = self.fund_table.rowCount()
            self.fund_table.insertRow(row)
            self.fund_table.setItem(row, 0, QTableWidgetItem(code))
            self.fund_table.setItem(row, 1, QTableWidgetItem(amount))
            self.fund_table.setItem(row, 2, QTableWidgetItem(profit))

            self.code_input.clear()
            self.amount_input.clear()
            self.profit_input.clear()

        def del_fund(self):
            rows = set(item.row() for item in self.fund_table.selectedItems())
            for row in sorted(rows, reverse=True):
                self.fund_table.removeRow(row)

        def start_analysis(self):
            if self.fund_table.rowCount() == 0:
                QMessageBox.information(self, "提示", "请先添加基金代码！")
                return

            fund_items = []
            for row in range(self.fund_table.rowCount()):
                code = self.fund_table.item(row, 0).text()
                amount = float(self.fund_table.item(row, 1).text() or 0)
                profit = float(self.fund_table.item(row, 2).text() or 0)
                fund_items.append({"code": code, "amount": amount, "profit": profit})

            self.analyze_btn.setEnabled(False)
            self.result_text.clear()
            self.status_label.setText("⏳ 正在拉取数据并计算指标...")

            self.worker = AnalyzeWorker(fund_items, self.cfg)
            self.worker.progress.connect(self.update_status)
            self.worker.finished.connect(self.show_results)
            self.worker.error.connect(self.show_error)
            self.worker.start()

        def update_status(self, msg):
            self.status_label.setText(msg)

        def show_results(self, results):
            self.analyze_btn.setEnabled(True)
            self.status_label.setText("✅ 分析完成")

            html = "<h2>📊 量化分析与持仓建议</h2>"
            for r in results:
                pos = r.get("position_advice")
                if not pos: continue

                # 用户持仓成本与盈亏测算
                user_amount = r.get("user_amount", 0)
                user_profit = r.get("user_profit", 0)
                cost_amount = user_amount - user_profit if user_amount > 0 else 0
                cur_nav = r["latest_nav"]

                html += f"<hr><h3>🧾 {r['name']} ({r['code']}) - {r['type']}</h3>"
                html += f"<b>最新净值:</b> {cur_nav} ({r['latest_date']}) "

                rt = r.get("realtime", {})
                if rt and not math.isnan(rt.get("gszzl", float("nan"))):
                    html += f"| 今日估值: {rt['gsz']} <b style='color:{'green' if rt['gszzl'] > 0 else 'red'}'>{rt['gszzl']:+.2f}%</b>"

                html += f"<br><b>量化信号:</b> {r['signal']['signal']} ({r['signal']['reasons']})"

                ai = r.get("ai_decision", {})
                if ai and "error" not in ai:
                    conf_pct = int(ai.get("confidence", 0) * 100)
                    html += (
                        f"<br><b>🤖 AI信号 (GLM):</b> {ai.get('ai_signal', '—')} "
                        f"| 置信度: {conf_pct}% "
                        f"| 风险等级: {ai.get('risk_level', '—')}/5"
                        f"<br><b>趋势判断:</b> {ai.get('trend_strength', '—')} "
                        f"| 信号一致性: {ai.get('signal_consistency', '—')}"
                    )
                    if ai.get("short_term_view"):
                        html += f"<br><b>短期展望:</b> {ai['short_term_view']}"
                    if ai.get("risk_warning"):
                        html += f"<br><span style='color:orange'><b>⚠️ 风险提示:</b> {ai['risk_warning']}</span>"
                elif ai.get("error"):
                    html += f"<br><span style='color:red'>🤖 AI分析失败: {ai['error']}</span>"

                if user_amount > 0:
                    html += f"<br><br><b style='color:blue'>💰 您的持仓分析:</b>"
                    html += f"<br>持仓金额: ¥{user_amount:,.2f} | 持仓收益: <span style='color:{'green' if user_profit >= 0 else 'red'}'>¥{user_profit:+,.2f}</span>"
                    if cost_amount > 0:
                        cost_nav = cost_nav = cost_amount / (user_amount / cur_nav) if cur_nav > 0 else 0
                        html += f"<br>估算成本净值: {cost_nav:.4f}"
                        profit_pct = (cur_nav / cost_nav - 1) * 100 if cost_nav > 0 else 0
                        html += f" | 当前收益率: <span style='color:{'green' if profit_pct >= 0 else 'red'}'>{profit_pct:+.2f}%</span>"

                html += f"<br><br><b>⚖️ 风险与仓位建议:</b>"
                if pos.fuse_triggered:
                    html += f"<br><span style='color:red; font-weight:bold'>⛔ 熔断触发: {pos.fuse_reason}</span>"
                else:
                    html += f"<br>Kelly建议仓位: {pos.kelly_fraction * 100:.1f}% | 建议金额: ¥{pos.suggested_amount:,.0f}"
                    html += f"<br>盈亏比: 1:{pos.risk_reward_ratio} | 日VaR(95%): ¥{pos.var_95:,.0f}"

                    html += f"<br><br><b>🛡️ 止损计划:</b>"
                    for sl in pos.stop_losses:
                        html += f"<br>- [{sl.label}] 净值 {sl.nav} ({sl.pct_from_current}%) ∵ {sl.trigger_reason}"

                    html += f"<br><br><b>🎯 止盈计划:</b>"
                    for tp in pos.take_profits:
                        html += f"<br>- [{tp.label}] 净值 {tp.nav} (+{tp.pct_from_current}%) → {tp.action}"

                # 技术指标摘要
                html += f"<br><br><b>📈 技术指标:</b>"
                html += f"<br>RSI: {r['rsi']:.1f} | MACD: {r['macd']['cross']} | 布林带: {r['bollinger']['position']}"
                html += f"<br>回踩信号: {r['pullback']['summary']} (得分: {r['pullback']['pullback_score']}/10)"

            self.result_text.setHtml(html)

        def show_error(self, err_msg):
            self.analyze_btn.setEnabled(True)
            self.status_label.setText("❌ 分析出错")
            QMessageBox.critical(self, "错误", f"分析过程中发生错误:\n{err_msg}")


    def launch_gui(cfg):
        import sys
        app = QApplication(sys.argv)
        window = FundMonitorWindow(cfg)
        window.show()
        sys.exit(app.exec_())

# ── 修改主入口，支持GUI启动 ──
if __name__ == "__main__":
    config = AgentConfig(
        api_key="sk-98d7e63d0c4e4d22bf067696b43430ca",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="glm-5.1",
    )

    # 启动GUI界面
    if HAS_PYQT:
        launch_gui(config)
    else:
        # 降级为命令行模式
        print("未检测到 PyQt5，以命令行模式运行...")
        run_with_agent(cfg=config, fund_codes=None, export_json=True)


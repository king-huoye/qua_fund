"""
trading_agent.py  —  Trading Agent 增强模块 v2
在原有 fund_monitor.py 基础上叠加：
  1. AI 决策层   ：DeepSeek / OpenAI-compatible API 驱动信号（结构化投研框架）
  2. 风险管理层  ：Half-Kelly 仓位、ATR 止损止盈、组合风险预算、情景分析
  3. 市场状态层  ：牛/熊/震荡识别，动态调整风险偏好
  4. JSON 导出   ：供 Artifact 看板消费

使用方式：
    from trading_agent import AgentConfig, run_with_agent

    cfg = AgentConfig(api_key="sk-xxx", base_url="https://api.deepseek.com")
    run_with_agent(cfg, export_json=True)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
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
    is_nan,
)


# ══════════════════════════════════════════════════════════════════
#  配置
# ══════════════════════════════════════════════════════════════════

# 基金类型 → 风险偏好映射（保守型基金降低仓位上限）
FUND_TYPE_RISK_MAP = {
    "货币型": 0.10,
    "债券型": 0.30,
    "偏债混合": 0.50,
    "平衡混合": 0.70,
    "偏股混合": 0.90,
    "股票型": 1.00,
    "指数型": 1.00,
    "QDII":   0.80,
    "FOF":    0.60,
    "另类":   0.50,
}

# 市场状态 → 全局风险调整系数
REGIME_RISK_ADJUST = {
    "bull":     1.2,   # 牛市可适度放大
    "sideways": 0.8,   # 震荡市收缩
    "bear":     0.4,   # 熊市大幅收缩
    "crisis":   0.2,   # 危机模式极保守
}


@dataclass
class AgentConfig:
    """Trading Agent 运行配置"""
    # AI 接口
    api_key: str = "sk-98d7e63d0c4e4d22bf067696b43430ca"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen3.7-plus"
    ai_timeout: int = 45

    # 风险管理
    total_capital: float = 100_000.0
    max_single_position_pct: float = 0.20
    max_drawdown_threshold: float = -0.10
    risk_free_rate: float = 0.025
    kelly_fraction: float = 0.5         # Half-Kelly（行业惯例，1.0=全仓Kelly）
    min_position_amount: float = 1000.0 # 最小建仓金额

    # 止损止盈
    stop_loss_atr_mult: float = 2.0    # 止损 = ATR × 倍数
    take_profit_rr_min: float = 1.5    # 最低盈亏比要求
    trailing_stop_pct: float = 0.03     # 移动止损回撤比例

    # 代理
    proxy: Optional[ProxyConfig] = None


# ══════════════════════════════════════════════════════════════════
#  市场状态识别
# ══════════════════════════════════════════════════════════════════

@dataclass
class MarketRegime:
    """市场状态识别结果"""
    regime: str              # bull / sideways / bear / crisis
    confidence: float        # 0-1
    trend_strength: float    # 趋势强度 0-100
    volatility_level: str    # low / normal / high / extreme
    description: str         # 人类可读描述
    risk_adjust: float       # 全局风险调整系数


def detect_market_regime(results: List[Dict[str, Any]]) -> MarketRegime:
    """
    基于组合整体技术面识别市场状态
    综合均线趋势、动量、波动率、回撤等指标
    """
    valid = [r for r in results if "error" not in r]
    if not valid:
        return MarketRegime(
            regime="sideways", confidence=0.0, trend_strength=50.0,
            volatility_level="normal", description="数据不足，默认中性",
            risk_adjust=0.8,
        )

    # 收集指标
    bull_count = sum(1 for r in valid if r["ma"]["trend"] in ("多头排列", "强势多头"))
    bear_count = sum(1 for r in valid if r["ma"]["trend"] in ("空头排列", "强势空头"))
    avg_momentum = np.mean([r["momentum"] for r in valid])
    avg_drawdown = np.mean([abs(r["drawdown"]["current_drawdown"]) for r in valid])
    max_dd = max(abs(r["drawdown"]["current_drawdown"]) for r in valid)
    avg_rsi = np.mean([r["rsi"] for r in valid if not math.isnan(r["rsi"])])
    volatilities = [r.get("volatility", float("nan")) for r in valid]
    avg_vol = np.nanmean(volatilities) if volatilities else 15.0

    n = len(valid)
    bull_pct = bull_count / n
    bear_pct = bear_count / n

    # 趋势强度
    trend_strength = 50 + (bull_pct - bear_pct) * 50 + (avg_momentum - 50) * 0.3
    trend_strength = max(0, min(100, trend_strength))

    # 波动率等级
    if avg_vol > 30:
        vol_level = "extreme"
    elif avg_vol > 22:
        vol_level = "high"
    elif avg_vol > 12:
        vol_level = "normal"
    else:
        vol_level = "low"

    # 综合判断
    score = 0.0
    score += (bull_pct - bear_pct) * 40          # 趋势占比
    score += (avg_momentum - 50) * 0.3           # 动量
    score += (50 - avg_rsi) * 0.2 if not math.isnan(avg_rsi) else 0  # RSI 偏离
    score -= max_dd * 1.5                         # 回撤惩罚
    score -= max(0, avg_vol - 15) * 0.5          # 波动率惩罚

    if score > 20 and avg_drawdown < 5:
        regime = "bull"
        desc = "市场处于多头趋势，多数基金均线多头排列，动量向上"
    elif score > 5:
        regime = "sideways"
        desc = "市场处于震荡格局，趋势不明朗，建议控制仓位"
    elif score > -15:
        regime = "bear"
        desc = "市场偏弱，空头信号增多，防御为主"
    else:
        regime = "crisis"
        desc = "市场极端弱势，高波动+深回撤，建议大幅降仓或清仓观望"

    # 置信度
    confidence = min(1.0, abs(score) / 30 + 0.3)
    risk_adjust = REGIME_RISK_ADJUST.get(regime, 0.8)

    return MarketRegime(
        regime=regime,
        confidence=round(confidence, 2),
        trend_strength=round(trend_strength, 1),
        volatility_level=vol_level,
        description=desc,
        risk_adjust=risk_adjust,
    )


# ══════════════════════════════════════════════════════════════════
#  风险管理层
# ══════════════════════════════════════════════════════════════════

@dataclass
class PositionAdvice:
    fund_code: str
    fund_name: str
    signal: str                    # 买入 / 分批买入 / 持有 / 减持 / 卖出
    kelly_fraction: float          # Half-Kelly 仓位比例
    suggested_amount: float        # 建议金额（元）
    suggested_shares: float        # 建议份额（估算）
    stop_loss_nav: float           # 止损净值
    take_profit_nav: float         # 止盈净值
    trailing_stop_nav: float       # 移动止损净值
    max_loss_amount: float         # 最大亏损金额（元）
    risk_reward_ratio: float       # 盈亏比
    fuse_triggered: bool           # 是否触发回撤熔断
    scenario: Dict[str, Any]       # 情景分析
    risk_budget_pct: float         # 风险预算占比
    advice_text: str               # 人类可读建议
    rationale: str                 # 决策逻辑摘要


def _half_kelly(win_rate: float, win_loss_ratio: float) -> float:
    """
    Half-Kelly 公式：f* = (b*p - q) / (2*b)
    行业惯例使用 Half-Kelly 降低过拟合风险
    全仓 Kelly 波动太大，Half-Kelly 是长期增长最优
    """
    if win_loss_ratio <= 0 or not (0 < win_rate < 1):
        return 0.0
    b, p, q = win_loss_ratio, win_rate, 1 - win_rate
    full_kelly = (b * p - q) / b
    half_kelly = full_kelly / 2
    return max(0.0, min(half_kelly, 0.25))  # Half-Kelly 上限 25%


def _estimate_win_rate(
    signal_score: int,
    momentum: int,
    rsi: float,
    ma_trend: str,
    pullback_score: int,
) -> float:
    """
    多因子胜率估算（加权评分法）
    权重基于经验校准，非回测精算
    """
    base = 0.48  # 基准胜率，略低于50%体现不确定性

    # 量化信号得分（权重 30%）
    base += signal_score * 0.025

    # 动量评分（权重 20%）
    if momentum > 65:
        base += 0.06
    elif momentum > 55:
        base += 0.03
    elif momentum < 35:
        base -= 0.06
    elif momentum < 45:
        base -= 0.03

    # 均线趋势（权重 20%）
    trend_boost = {
        "强势多头": 0.08, "多头排列": 0.05, "粘合": 0.0,
        "空头排列": -0.05, "强势空头": -0.08,
    }
    base += trend_boost.get(ma_trend, 0.0)

    # RSI（权重 15%）
    if not math.isnan(rsi):
        if rsi < 25:
            base += 0.07   # 深度超卖反弹概率高
        elif rsi < 35:
            base += 0.04
        elif rsi > 80:
            base -= 0.07   # 极度超买
        elif rsi > 70:
            base -= 0.04

    # 回踩信号（权重 15%）
    if pullback_score >= 7:
        base += 0.05
    elif pullback_score >= 5:
        base += 0.02
    elif pullback_score <= 2:
        base -= 0.03

    return max(0.25, min(0.75, base))


def _estimate_win_loss_ratio(
    sharpe: float,
    volatility: float,
    drawdown_cur: float,
) -> float:
    """
    盈亏比估算：基于夏普比率 + 波动率 + 回撤
    高夏普 → 高盈亏比；高波动+深回撤 → 降低
    """
    if not math.isnan(sharpe) and sharpe > 0:
        rr = max(1.0, min(sharpe * 0.6 + 0.5, 3.5))
    else:
        rr = 1.2  # 默认保守

    # 波动率惩罚
    if not math.isnan(volatility):
        if volatility > 25:
            rr *= 0.85
        elif volatility > 20:
            rr *= 0.92

    # 回撤惩罚
    if drawdown_cur < -8:
        rr *= 0.8
    elif drawdown_cur < -5:
        rr *= 0.9

    return max(0.8, round(rr, 2))


def _calc_scenario_analysis(
    nav: float,
    amount: float,
    vol: float,
    win_rate: float,
    rr: float,
) -> Dict[str, Any]:
    """
    情景分析：乐观 / 基准 / 悲观 三种情景的预期收益
    """
    daily_vol = (vol / 100 / math.sqrt(252)) if not math.isnan(vol) else 0.01
    # 20 个交易日的情景
    period_vol = daily_vol * math.sqrt(20)

    scenarios = {}
    for label, multiplier in [("optimistic", 1.5), ("base", 1.0), ("pessimistic", 0.5)]:
        exp_return = (win_rate * rr - (1 - win_rate)) * multiplier
        price_change = nav * exp_return * period_vol * 5
        pnl = round(amount * exp_return * period_vol * 5, 2)
        scenarios[label] = {
            "expected_return_pct": round(exp_return * period_vol * 100 * 5, 2),
            "expected_pnl": pnl,
            "probability": round(win_rate if label != "pessimistic" else 1 - win_rate, 2),
        }

    # 期望值（综合）
    ev = (
        scenarios["optimistic"]["expected_pnl"] * 0.25
        + scenarios["base"]["expected_pnl"] * 0.50
        + scenarios["pessimistic"]["expected_pnl"] * 0.25
    )
    scenarios["expected_value"] = round(ev, 2)

    return scenarios


def calc_position_advice(
    result: Dict[str, Any],
    cfg: AgentConfig,
    market_regime: MarketRegime,
) -> PositionAdvice:
    """为单只基金计算仓位建议（Half-Kelly + 市场状态 + 风险预算）"""
    code = result["code"]
    name = result["name"]
    signal_info = result["signal"]
    signal = signal_info["signal"]
    score = signal_info["score"]
    nav = result["latest_nav"]
    drawdown_cur = result["drawdown"]["current_drawdown"]
    momentum = result["momentum"]
    rsi = result.get("rsi", float("nan"))
    sharpe = result.get("sharpe", float("nan"))
    vol = result.get("volatility", float("nan"))
    ma_trend = result["ma"]["trend"]
    pullback_score = result["pullback"]["pullback_score"]
    fund_type = result.get("type", "股票型")

    # ── 熔断检查 ──────────────────────────────────────────────────
    fuse = drawdown_cur / 100 < cfg.max_drawdown_threshold
    if fuse:
        return PositionAdvice(
            fund_code=code, fund_name=name, signal="卖出",
            kelly_fraction=0.0, suggested_amount=0.0, suggested_shares=0.0,
            stop_loss_nav=0.0, take_profit_nav=0.0, trailing_stop_nav=0.0,
            max_loss_amount=0.0, risk_reward_ratio=0.0,
            fuse_triggered=True,
            scenario={},
            risk_budget_pct=0.0,
            advice_text=(
                f"⛔ 熔断触发：当前回撤 {drawdown_cur:.1f}% 超过阈值 "
                f"{cfg.max_drawdown_threshold*100:.0f}%，建议立即止损离场"
            ),
            rationale="回撤超限，风控优先",
        )

    # ── Half-Kelly 仓位 ─────────────────────────────────────────────
    win_rate = _estimate_win_rate(score, momentum, rsi, ma_trend, pullback_score)
    rr = _estimate_win_loss_ratio(sharpe, vol, drawdown_cur)
    kelly = _half_kelly(win_rate, rr)

    # 根据操作信号截断
    signal_cap = {
        "买入": 1.0, "分批买入": 0.6, "持有": 0.3,
        "观察": 0.1, "减持": 0.0, "卖出": 0.0,
    }
    kelly *= signal_cap.get(signal, 0.5)

    # 基金类型风险调整
    type_adjust = FUND_TYPE_RISK_MAP.get(fund_type, 0.7)
    kelly *= type_adjust

    # 市场状态风险调整
    kelly *= market_regime.risk_adjust

    # 单只上限
    kelly = min(kelly, cfg.max_single_position_pct)

    # 低于最小建仓额则置零
    if cfg.total_capital * kelly < cfg.min_position_amount:
        kelly = 0.0

    # ── 金额 & 份额 ────────────────────────────────────────────────
    amount = round(cfg.total_capital * kelly, 2)
    shares = round(amount / nav, 2) if nav > 0 else 0.0

    # ── ATR 止损止盈 ───────────────────────────────────────────────
    # 用年化波动率反推日ATR，再乘以倍数
    daily_vol = (vol / 100 / math.sqrt(252)) if not math.isnan(vol) else 0.01
    atr_proxy = nav * daily_vol  # ATR 近似

    stop_loss_dist = atr_proxy * cfg.stop_loss_atr_mult
    stop_loss_pct = stop_loss_dist / nav
    # 确保盈亏比达到最低要求
    take_profit_pct = max(stop_loss_pct * rr, stop_loss_pct * cfg.take_profit_rr_min)

    stop_loss_nav = round(nav - stop_loss_dist, 4)
    take_profit_nav = round(nav + take_profit_pct * nav, 4)
    trailing_stop_nav = round(nav * (1 - cfg.trailing_stop_pct), 4)
    max_loss = round(amount * stop_loss_pct, 2)

    # ── 风险预算 ──────────────────────────────────────────────────
    # 该基金在组合中占用的风险预算（波动率贡献）
    fund_vol = vol / 100 if not math.isnan(vol) else 0.15
    risk_budget = round(kelly * fund_vol * 100, 2)  # 占总资金的风险百分比

    # ── 情景分析 ──────────────────────────────────────────────────
    scenario = _calc_scenario_analysis(nav, amount, vol, win_rate, rr)

    # ── 建议文本 & 决策逻辑 ──────────────────────────────────────
    rationale_parts = []
    if signal in ("买入", "分批买入"):
        action = f"建议投入 ¥{amount:,.0f}（约 {shares:.1f} 份）"
        rationale_parts.append(f"量化信号「{signal}」得分{score}")
        if pullback_score >= 5:
            rationale_parts.append(f"回踩得分{pullback_score}/10支撑较强")
        rationale_parts.append(f"Half-Kelly仓位{kelly*100:.1f}%")
    elif signal == "持有":
        action = "继续持有，暂不加仓"
        rationale_parts.append("当前信号中性")
    elif signal in ("减持", "卖出"):
        action = "建议减持或止盈离场"
        rationale_parts.append(f"信号「{signal}」偏空")
    else:
        action = "观察等待，信号待明确"
        rationale_parts.append("信号不明确，暂不操作")

    # 市场状态提示
    if market_regime.regime in ("bear", "crisis"):
        rationale_parts.append(f"市场{market_regime.description[:6]}，仓位已收缩")
    elif market_regime.regime == "bull":
        rationale_parts.append("市场多头，适度积极")

    advice_text = (
        f"{action}。止损位 {stop_loss_nav:.4f}（-{stop_loss_pct*100:.1f}%），"
        f"目标位 {take_profit_nav:.4f}（+{take_profit_pct*100:.1f}%），"
        f"移动止损 {trailing_stop_nav:.4f}，"
        f"盈亏比 1:{rr:.1f}，Half-Kelly {kelly*100:.1f}%，"
        f"风险预算 {risk_budget:.2f}%"
    )

    return PositionAdvice(
        fund_code=code, fund_name=name, signal=signal,
        kelly_fraction=round(kelly, 4),
        suggested_amount=amount, suggested_shares=shares,
        stop_loss_nav=stop_loss_nav, take_profit_nav=take_profit_nav,
        trailing_stop_nav=trailing_stop_nav,
        max_loss_amount=max_loss, risk_reward_ratio=round(rr, 2),
        fuse_triggered=False,
        scenario=scenario,
        risk_budget_pct=risk_budget,
        advice_text=advice_text,
        rationale="；".join(rationale_parts),
    )


def calc_portfolio_correlation(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """计算组合内各基金的净值相关性矩阵（用于分散化评估）"""
    nav_dict: Dict[str, pd.Series] = {}
    for r in results:
        if "error" not in r and "_df" in r:
            df = r["_df"].set_index("date")["nav"]
            nav_dict[r["code"]] = df

    if len(nav_dict) < 2:
        return {
            "matrix": {}, "avg_corr": float("nan"),
            "diversification_score": float("nan"),
            "warning": "样本不足，无法计算组合相关性",
        }

    ret_df = pd.DataFrame({
        code: s.pct_change() for code, s in nav_dict.items()
    }).dropna()

    corr = ret_df.corr().round(3)
    matrix = corr.to_dict()

    # 平均相关系数（排除对角线）
    codes = list(nav_dict.keys())
    n = len(codes)
    total, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            v = corr.iloc[i, j]
            if not math.isnan(v):
                total += v
                cnt += 1
    avg_corr = round(total / cnt, 3) if cnt > 0 else float("nan")

    # 分散化评分：1 - avg_corr，越高越好
    div_score = round((1 - avg_corr) * 100, 1) if not math.isnan(avg_corr) else float("nan")

    warning = ""
    if not math.isnan(avg_corr):
        if avg_corr > 0.85:
            warning = "⛔ 组合高度同质化（相关性>0.85），分散化几乎无效，强烈建议替换高相关基金"
        elif avg_corr > 0.7:
            warning = "⚠️ 组合相关性偏高（>0.7），分散化不足，建议降低同类基金权重或引入低相关品种"
        elif avg_corr > 0.5:
            warning = "ℹ️ 组合相关性中等，分散化效果一般，可进一步优化"
        elif avg_corr > 0.3:
            warning = "✅ 组合分散化良好，相关性适中"
        else:
            warning = "🌟 组合分散化优秀（相关性<0.3），风险分散效果显著"

    return {
        "matrix": matrix,
        "avg_corr": avg_corr,
        "diversification_score": div_score,
        "warning": warning,
    }


def calc_portfolio_risk_budget(
    positions: List[PositionAdvice],
    cfg: AgentConfig,
) -> Dict[str, Any]:
    """
    组合级风险预算汇总
    确保组合总风险敞口不超过合理范围
    """
    active = [p for p in positions if not p.fuse_triggered and p.suggested_amount > 0]
    if not active:
        return {
            "total_risk_budget": 0.0,
            "total_suggested": 0.0,
            "cash_reserve_pct": 1.0,
            "max_single_loss": 0.0,
            "status": "无建仓建议",
        }

    total_suggested = sum(p.suggested_amount for p in active)
    total_risk = sum(p.risk_budget_pct for p in active)
    max_single_loss = max(p.max_loss_amount for p in active)
    cash_reserve = 1.0 - total_suggested / cfg.total_capital

    # 风险预算上限检查
    risk_status = "正常"
    if total_risk > 8:
        risk_status = "⚠️ 组合风险预算偏高（>8%），建议缩减仓位"
    elif total_risk > 5:
        risk_status = "ℹ️ 组合风险预算中等"
    else:
        risk_status = "✅ 组合风险预算可控"

    if cash_reserve < 0.2:
        risk_status += "；现金储备不足20%，流动性风险偏高"

    return {
        "total_risk_budget": round(total_risk, 2),
        "total_suggested": round(total_suggested, 2),
        "cash_reserve_pct": round(cash_reserve, 3),
        "max_single_loss": round(max_single_loss, 2),
        "position_count": len(active),
        "status": risk_status,
    }


# ══════════════════════════════════════════════════════════════════
#  AI 决策层（DeepSeek / OpenAI-compatible）
# ══════════════════════════════════════════════════════════════════

AGENT_SYSTEM_PROMPT = """你是一位拥有CFA资质的中国公募基金高级投资顾问，擅长量化分析与基本面结合的投研框架。

你的核心分析框架：
1. 趋势判断（Trend）：均线排列、MACD方向、布林带位置 → 确定主趋势方向
2. 动量确认（Momentum）：RSI超买超卖、动量评分、短期收益率 → 确认趋势强度
3. 估值定位（Valuation）：回撤深度、布林带偏离、历史分位 → 确定入场性价比
4. 风险评估（Risk）：波动率、最大回撤、夏普比率 → 确定仓位安全边界
5. 时机把握（Timing）：回踩支撑、MACD金叉、RSI拐头 → 确定操作时机

决策原则：
- 债券型/货币型基金：保守评分，信号偏向"持有"或"分批"
- 股票型/指数型基金：可适当积极，但必须严格风控
- 信号冲突时（如趋势多但RSI超买），降低置信度，偏向保守
- 必须给出明确的风险等级和关键风险因素

输出要求：
1. 只输出纯 JSON，不要 markdown 代码块，不要任何解释文字
2. 风险等级：1=极低风险（货币型），2=低风险（纯债），3=中等风险（混合），4=较高风险（偏股），5=极高风险（高波动股票型）
3. confidence 表示你对该判断的把握程度，考虑信号一致性"""

AGENT_USER_TEMPLATE = """请基于以下数据完成专业投研分析：

═══ 基金概况 ═══
名称：{name}（{code}）
类型：{fund_type}
最新净值：{nav}（{date}）
今日估算涨幅：{gszzl}

═══ 技术面分析 ═══
【趋势】{trend}  MA5={ma5}  MA20={ma20}  MA60={ma60}
【动量】RSI(14)={rsi}   MACD：{macd_cross}（DIF={macd_dif}）
【估值】布林带{boll_pos}  带宽{boll_bw}%  当前偏离均值程度
【回踩】{pullback_summary}（得分 {pb_score}/10）

═══ 风险指标 ═══
当前回撤：{cur_dd}%  历史最大回撤：{max_dd}%
年化波动率：{vol}%  夏普比率：{sharpe}
动量评分：{momentum}/100

══️ 近期收益表现 ═══
1周={r1w}%  1月={r1m}%  3月={r3m}%  6月={r6m}%

请综合分析后输出决策JSON（只输出JSON，不要其他内容）：
{{
  "ai_signal": "买入|分批买入|持有|观察|减持|卖出",
  "ai_score": 整数(-5到5, 负数=看空, 正数=看多),
  "confidence": 0.0到1.0,
  "risk_level": 1到5,
  "trend_assessment": "1句趋势判断",
  "momentum_assessment": "1句动量判断",
  "valuation_assessment": "1句估值/性价比判断",
  "key_factors": ["最多3条最关键的因素，每条不超过15字"],
  "short_term_view": "1-2句短期操作建议，具体到加减仓节奏",
  "risk_warning": "1句最核心的风险提示",
  "suggested_action": "1句最具体的操作指令，如'可于X附近分两批建仓'"
}}"""


def _call_ai(prompt: str, cfg: AgentConfig) -> Dict[str, Any]:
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
        "max_tokens": 4000,
        "temperature": 0.1,
    }
    url = url = cfg.base_url.rstrip("/") + "/chat/completions"
    resp = requests.post(url, headers=headers, json=payload, timeout=cfg.ai_timeout)
    resp.raise_for_status()

    raw = resp.json()
    choices = raw.get("choices") or []
    if not choices:
        raise ValueError(f"API 返回无 choices 字段: {raw}")

    message = choices[0].get("message", {})
    content = message.get("content") or ""
    content = content.strip()

    # 思考模型 content 为空时，从 reasoning_content 里提取 JSON
    if not content:
        reasoning = message.get("reasoning_content") or ""
        start = reasoning.rfind("{")
        end   = reasoning.rfind("}")
        if start != -1 and end != -1 and end > start:
            content = reasoning[start:end + 1]
        else:
            raise ValueError("content 与 reasoning_content 均无法提取 JSON")

    # 清理 markdown 包裹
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
    if not cfg.api_key:
        return {"error": "未配置 API Key，跳过 AI 决策"}

    r = result
    rt = r.get("realtime", {})
    gszzl = rt.get("gszzl", float("nan"))
    gszzl_str = f"{gszzl:+.2f}%" if not (isinstance(gszzl, float) and math.isnan(gszzl)) else "—"

    def _fmt(v: Any) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    prompt = AGENT_USER_TEMPLATE.format(
        name=r["name"], code=r["code"], fund_type=r["type"],
        nav=r["latest_nav"], date=r["latest_date"], gszzl=gszzl_str,
        trend=r["ma"]["trend"], ma5=r["ma"]["ma5"],
        ma20=r["ma"]["ma20"], ma60=r["ma"]["ma60"],
        rsi=_fmt(r["rsi"]),
        macd_cross=r["macd"]["cross"], macd_dif=r["macd"]["dif"],
        boll_pos=r["bollinger"]["position"],
        boll_bw=_fmt(r["bollinger"]["band_width"]),
        pullback_summary=r["pullback"]["summary"],
        pb_score=r["pullback"]["pullback_score"],
        cur_dd=r["drawdown"]["current_drawdown"],
        max_dd=r["drawdown"]["max_drawdown"],
        vol=_fmt(r.get("volatility")), sharpe=_fmt(r.get("sharpe")),
        momentum=r["momentum"],
        r1w=_fmt(r["returns"]["1w"]), r1m=_fmt(r["returns"]["1m"]),
        r3m=_fmt(r["returns"]["3m"]), r6m=_fmt(r["returns"]["6m"]),
    )

    try:
        return _call_ai(prompt, cfg)
    except requests.exceptions.Timeout:
        return {"error": "AI 请求超时"}
    except json.JSONDecodeError as e:
        return {"error": f"AI 返回格式错误: {e}"}
    except Exception as e:
        return {"error": str(e)}


# ══════════════════════════════════════════════════════════════════
#  JSON 导出（供 Artifact 看板消费）
# ══════════════════════════════════════════════════════════════════

def _safe(v: Any) -> Any:
    """将 nan/inf 转为 None 以便 JSON 序列化"""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, dict):
        return {k: _safe(vv) for k, vv in v.items()}
    if isinstance(v, list):
        return [_safe(i) for i in v]
    return v


def print_agent_report(
    results: List[Dict[str, Any]],
    positions: List[PositionAdvice],
    corr: Dict[str, Any],
    market_regime: MarketRegime,
    risk_budget: Dict[str, Any],
) -> None:
    """将量化数据 + AI 决策 + 仓位建议拼接为专业报告"""
    pos_map = {p.fund_code: p for p in positions}

    print("\n" + "═" * 72)
    print(f"  📋 Trading Agent 专业分析报告  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("═" * 72)

    # ── 市场状态总览 ─────────────────────────────────────────────
    regime_icons = {"bull": "🟢", "sideways": "🟡", "bear": "🔴", "crisis": "⛔"}
    regime_names = {"bull": "多头趋势", "sideways": "震荡格局", "bear": "弱势市场", "crisis": "危机模式"}
    icon = regime_icons.get(market_regime.regime, "⚪")
    rname = regime_names.get(market_regime.regime, "未知")
    print(f"\n  {icon} 市场状态：{rname}（置信度 {market_regime.confidence*100:.0f}%）")
    print(f"     趋势强度 {market_regime.trend_strength:.0f}/100  |  波动率水平：{market_regime.volatility_level}")
    print(f"     {market_regime.description}")
    print(f"     全局风险调整系数：{market_regime.risk_adjust}（>1 放大仓位，<1 收缩仓位）")

    # ── 逐基金分析 ─────────────────────────────────────────────
    for r in results:
        if "error" in r:
            print(f"\n  ⚠️  {r['code']} {r['name']} 数据异常，跳过")
            continue

        pos = pos_map.get(r["code"])
        ai = r.get("ai_decision", {})
        rt = r.get("realtime", {})

        # ── 标题行 ──────────────────────────────────────────────
        print(f"\n{'─' * 72}")
        q_sig = r["signal"]["signal"]
        ai_sig = ai.get("ai_signal", "—")
        ai_score = ai.get("ai_score", 0)
        score_bar = ("+" * max(0, ai_score)) + ("−" * max(0, -ai_score)) if ai_score else "○"
        print(f"  【{r['name']}】（{r['code']}）{r['type']}")
        print(f"  净值 {r['latest_nav']}（{r['latest_date']}）")
        print(f"  量化信号：{q_sig}  |  AI信号：{ai_sig}（评分 {score_bar}）")

        # ── 实时估值 ─────────────────────────────────────────────
        if rt and "error" not in rt and rt.get("gszzl") is not None:
            tag = "盘中实时" if rt.get("is_trading") else "盘后参考"
            gszzl = rt["gszzl"]
            direction = "📈" if gszzl > 0 else "📉" if gszzl < 0 else "➡️"
            print(f"  {direction} 今日估算 {rt.get('gsz', '—')}，{direction}{'上涨' if gszzl > 0 else '下跌'} {abs(gszzl):.2f}%（{tag}，{rt.get('gztime', '')}）")

        # ── 技术面综合 ───────────────────────────────────────────
        ma = r["ma"]
        boll = r["bollinger"]
        rsi = r["rsi"]
        macd = r["macd"]
        pb = r["pullback"]
        dd = r["drawdown"]
        vol = r.get("volatility")
        sharpe = r.get("sharpe")

        rsi_label = "超买⚠️" if rsi > 70 else "超卖💡" if rsi < 30 else "中性" if not math.isnan(rsi) else "—"
        rsi_str = f"RSI {rsi:.0f}（{rsi_label}）" if not math.isnan(rsi) else "RSI —"
        print(f"  技术面：{ma['trend']}，{rsi_str}，MACD {macd['cross']}，布林{boll['position']}")
        print(f"  回踩信号：{pb['summary']}（得分 {pb['pullback_score']}/10）")
        dd_str = f"  风险指标：回撤 {dd['current_drawdown']:.1f}%（最大 {dd['max_drawdown']:.1f}%）"
        if vol and sharpe and not math.isnan(vol) and not math.isnan(sharpe):
            dd_str += f"，波动率 {vol:.1f}%，夏普 {sharpe:.2f}"
        print(dd_str)

        # ── 收益表现 ─────────────────────────────────────────────
        ret = r["returns"]
        parts = []
        for label, key in [("1周", "1w"), ("1月", "1m"), ("3月", "3m"), ("6月", "6m")]:
            v = ret.get(key)
            if v is not None:
                sign = "+" if v >= 0 else ""
                parts.append(f"{label}{sign}{v:.2f}%")
        if parts:
            print(f"  收益表现：{'  |  '.join(parts)}")

        # ── AI 决策详情 ──────────────────────────────────────────
        if ai and "error" not in ai:
            conf_pct = int((ai.get("confidence", 0)) * 100)
            risk_lv = ai.get("risk_level", "—")
            factors = ai.get("key_factors", [])

            print(f"  ┌─ AI 投研研判（置信度 {conf_pct}%，风险等级 {risk_lv}/5）")
            for f in factors[:3]:
                print(f"  │  • {f}")
            trend_a = ai.get("trend_assessment", "")
            mom_a = ai.get("momentum_assessment", "")
            val_a = ai.get("valuation_assessment", "")
            if trend_a:
                print(f"  │  趋势：{trend_a}")
            if mom_a:
                print(f"  │  动量：{mom_a}")
            if val_a:
                print(f"  │  估值：{val_a}")
            view = ai.get("short_term_view", "")
            action = ai.get("suggested_action", "")
            if view:
                print(f"  │  短期看法：{view}")
            if action:
                print(f"  │  操作建议：{action}")
            warning = ai.get("risk_warning", "")
            if warning:
                print(f"  └─ ⚠️ {warning}")
        elif ai.get("error"):
            print(f"  AI决策：获取失败（{ai['error']}）")

        # ── 仓位建议 ─────────────────────────────────────────────
        if pos:
            if pos.fuse_triggered:
                print(f"  ⛔ {pos.advice_text}")
            else:
                kelly_pct = pos.kelly_fraction * 100
                print(f"  📐 仓位建议：Half-Kelly {kelly_pct:.1f}%，风险预算 {pos.risk_budget_pct:.2f}%")
                print(f"     {pos.advice_text}")
                if pos.scenario:
                    sc = pos.scenario
                    base = sc.get("base", {})
                    ev = sc.get("expected_value", 0)
                    print(f"     情景分析：乐观 +¥{sc.get('optimistic',{}).get('expected_pnl',0):,.0f}  "
                          f"基准 +¥{base.get('expected_pnl',0):,.0f}  "
                          f"悲观 ¥{sc.get('pessimistic',{}).get('expected_pnl',0):,.0f}  "
                          f"期望值 ¥{ev:,.0f}")
                if pos.rationale:
                    print(f"     决策逻辑：{pos.rationale}")

        # ── 预警 ─────────────────────────────────────────────────
        danger_alerts = [(lv, msg) for lv, msg in r["alerts"] if lv != "ok"]
        if danger_alerts:
            icons = {"danger": "🔴", "warning": "🟡", "caution": "🟠", "info": "🔵"}
            for lv, msg in danger_alerts:
                print(f"  {icons.get(lv, '•')} {msg}")

    # ── 组合总结 ─────────────────────────────────────────────────
    print(f"\n{'═' * 72}")
    print(f"  📐 组合风险报告")
    print(f"  {'─' * 68}")

    # 市场状态
    print(f"  市场环境：{icon} {rname}（风险调整 ×{market_regime.risk_adjust}）")

    # 相关性
    print(f"  组合相关性：{corr['avg_corr']}  |  分散化评分：{corr.get('diversification_score', '—')}/100")
    print(f"  {corr['warning']}")

    # 信号汇总
    buy_names = [r["name"] for r in results if "error" not in r and r["signal"]["signal"] in ("买入", "分批买入")]
    sell_names = [r["name"] for r in results if "error" not in r and r["signal"]["signal"] in ("减持", "卖出")]
    hold_names = [r["name"] for r in results if "error" not in r and r["signal"]["signal"] == "持有"]
    fuse_names = [p.fund_name for p in positions if p.fuse_triggered]

    if buy_names:
        print(f"  🟢 买入信号：{'、'.join(buy_names)}")
    if hold_names:
        print(f"  ⚪ 持有信号：{'、'.join(hold_names)}")
    if sell_names:
        print(f"  🔴 减持/卖出：{'、'.join(sell_names)}")
    if fuse_names:
        print(f"  ⛔ 回撤熔断：{'、'.join(fuse_names)}，建议止损离场")

    # 风险预算
    print(f"  {'─' * 68}")
    print(f"  风险预算：{risk_budget['status']}")
    print(f"  总风险敞口 {risk_budget['total_risk_budget']:.2f}%  |  "
          f"建议总投入 ¥{risk_budget['total_suggested']:,.0f}  |  "
          f"现金储备 {risk_budget['cash_reserve_pct']*100:.0f}%  |  "
          f"单笔最大亏损 ¥{risk_budget['max_single_loss']:,.0f}")

    # 情景汇总
    active_positions = [p for p in positions if not p.fuse_triggered and p.suggested_amount > 0]
    if active_positions:
        total_ev = sum(p.scenario.get("expected_value", 0) for p in active_positions)
        total_opt = sum(p.scenario.get("optimistic", {}).get("expected_pnl", 0) for p in active_positions)
        total_pess = sum(p.scenario.get("pessimistic", {}).get("expected_pnl", 0) for p in active_positions)
        print(f"  组合情景：乐观 +¥{total_opt:,.0f}  |  悲观 ¥{total_pess:,.0f}  |  期望值 ¥{total_ev:,.0f}")

    print("═" * 72 + "\n")


def export_dashboard_json(
    results: List[Dict[str, Any]],
    positions: List[PositionAdvice],
    portfolio_corr: Dict[str, Any],
    market_regime: MarketRegime,
    risk_budget: Dict[str, Any],
    filename: str = "dashboard_data.json",
) -> Dict[str, Any]:
    """生成供 Artifact 看板使用的 JSON 数据"""
    pos_map = {p.fund_code: p for p in positions}

    funds_out = []
    for r in results:
        if "error" in r:
            funds_out.append({"code": r["code"], "name": r["name"], "error": r["error"]})
            continue

        pos = pos_map.get(r["code"])
        rt = r.get("realtime", {})

        funds_out.append(_safe({
            "code": r["code"],
            "name": r["name"],
            "type": r["type"],
            "latest_nav": r["latest_nav"],
            "latest_date": r["latest_date"],
            "realtime": {
                "gsz":        rt.get("gsz"),
                "gszzl":      rt.get("gszzl"),
                "gztime":     rt.get("gztime", ""),
                "is_trading": rt.get("is_trading", False),
            },
            "returns": r["returns"],
            "indicators": {
                "rsi":      r["rsi"],
                "macd":     r["macd"]["cross"],
                "macd_hist": r["macd"]["hist"],
                "boll_pos": r["bollinger"]["position"],
                "boll_bw":  r["bollinger"]["band_width"],
                "ma_trend": r["ma"]["trend"],
                "ma5":      r["ma"]["ma5"],
                "ma20":     r["ma"]["ma20"],
                "ma60":     r["ma"]["ma60"],
            },
            "risk": {
                "max_drawdown":     r["drawdown"]["max_drawdown"],
                "current_drawdown": r["drawdown"]["current_drawdown"],
                "volatility":       r.get("volatility"),
                "sharpe":           r.get("sharpe"),
                "momentum":         r["momentum"],
            },
            "pullback": {
                "score":   r["pullback"]["pullback_score"],
                "summary": r["pullback"]["summary"],
                "near_ma": r["pullback"]["near_ma"],
                "deviation": r["pullback"]["current_deviation"],
            },
            "quant_signal": {
                "signal":  r["signal"]["signal"],
                "score":   r["signal"]["score"],
                "reasons": r["signal"]["reasons"],
            },
            "ai_decision": r.get("ai_decision", {}),
            "position": _safe(asdict(pos)) if pos else None,
            "alerts": r["alerts"],
        }))

    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market_regime": _safe({
            "regime":           market_regime.regime,
            "confidence":       market_regime.confidence,
            "trend_strength":   market_regime.trend_strength,
            "volatility_level": market_regime.volatility_level,
            "description":      market_regime.description,
            "risk_adjust":      market_regime.risk_adjust,
        }),
        "funds": funds_out,
        "portfolio": _safe({
            "avg_correlation":     portfolio_corr["avg_corr"],
            "diversification_score": portfolio_corr.get("diversification_score"),
            "correlation_warning": portfolio_corr["warning"],
            "correlation_matrix":  portfolio_corr["matrix"],
            "risk_budget":         risk_budget,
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
    完整运行入口：数据采集 → 量化分析 → 市场状态识别 → AI 决策 → 风险管理 → JSON 导出

    Args:
        cfg:        AgentConfig 配置
        fund_codes: 指定基金代码列表，None = 全部
        export_json: 是否导出看板 JSON
        json_file:  JSON 文件名
    """
    targets = [f for f in FUND_LIST if f["code"] in fund_codes] if fund_codes else FUND_LIST
    session = create_session(proxy=cfg.proxy)

    print(f"\n🤖 Trading Agent v2 启动  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"   模型：{cfg.model}  |  基金：{len(targets)} 只  |  Kelly 系数：{cfg.kelly_fraction}")
    if not cfg.api_key:
        print("   ⚠️  未配置 API Key，将跳过 AI 决策步骤")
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

        # 3. 市场状态识别
        print("🌐 识别市场状态...")
        market_regime = detect_market_regime(results)
        regime_names = {"bull": "多头🟢", "sideways": "震荡🟡", "bear": "弱势🔴", "crisis": "危机⛔"}
        print(f"   → {regime_names.get(market_regime.regime, '未知')}（置信度 {market_regime.confidence*100:.0f}%，"
              f"风险调整 ×{market_regime.risk_adjust}）")
        print()

        # 4. AI 决策（并发，节约时间）
        if cfg.api_key:
            print("🧠 AI 投研推理中...")
            from concurrent.futures import ThreadPoolExecutor, as_completed
            ai_futures = {}
            with ThreadPoolExecutor(max_workers=4) as pool:
                for r in results:
                    if "error" not in r:
                        fut = pool.submit(get_ai_decision, r, cfg)
                        ai_futures[fut] = r["code"]

            for fut in as_completed(ai_futures):
                code = ai_futures[fut]
                try:
                    ai_res = fut.result()
                except Exception as e:
                    ai_res = {"error": str(e)}
                for r in results:
                    if r.get("code") == code:
                        r["ai_decision"] = ai_res
                        status = "✅" if "error" not in ai_res else "❌"
                        sig = ai_res.get("ai_signal", ai_res.get("error", ""))
                        conf = int(ai_res.get("confidence", 0) * 100)
                        print(f"  {status} {code} → {sig}（置信度 {conf}%）")
            print()

        # 5. 风险管理 & 仓位
        print("⚖️  风险管理计算（Half-Kelly + 市场状态调整）...")
        positions = []
        for r in results:
            if "error" not in r:
                pos = calc_position_advice(r, cfg, market_regime)
                positions.append(pos)
                fuse = "⛔熔断" if pos.fuse_triggered else f"HK={pos.kelly_fraction*100:.1f}%"
                print(f"  {r['code']} {r['name']}  {pos.signal}  {fuse}  ¥{pos.suggested_amount:,.0f}  "
                      f"RR={pos.risk_reward_ratio:.1f}")

        # 6. 组合相关性
        print("\n📐 计算组合相关性...")
        corr = calc_portfolio_correlation(results)
        print(f"  平均相关系数：{corr['avg_corr']}  分散化评分：{corr.get('diversification_score', '—')}/100")

        # 7. 组合风险预算
        print("\n💰 计算组合风险预算...")
        risk_budget = calc_portfolio_risk_budget(positions, cfg)
        print(f"  总风险敞口：{risk_budget['total_risk_budget']:.2f}%  "
              f"现金储备：{risk_budget['cash_reserve_pct']*100:.0f}%  "
              f"{risk_budget['status']}")

        # 8. 打印专业报告
        print_agent_report(results, positions, corr, market_regime, risk_budget)

        # 9. 导出 JSON
        if export_json:
            export_dashboard_json(results, positions, corr, market_regime, risk_budget, json_file)

        return results

    finally:
        session.close()


# ── 直接运行入口（python trading_agent.py）────────────────────────

if __name__ == "__main__":
    config = AgentConfig()

    run_with_agent(
        cfg=config,
        fund_codes=None,
        export_json=True,
        json_file="dashboard_claw.json",
    )
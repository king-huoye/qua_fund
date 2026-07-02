"""
trading_agent.py  —  Trading Agent 增强模块
在原有 fund_monitor.py 基础上叠加：
  1. AI 决策层   ：DeepSeek / OpenAI-compatible API 驱动信号
  2. 风险管理层  ：Kelly 仓位、止损止盈、组合相关性
  3. JSON 导出   ：供 Artifact 看板消费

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
from typing import Any, Dict, List, Optional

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

@dataclass
class AgentConfig:
    """Trading Agent 运行配置"""
    # AI 接口
    api_key: str = "sk-df31601489f14381a7844e701e653ec5"                              # DeepSeek / OpenAI key
    base_url: str = "https://api.deepseek.com"    # 或 https://api.openai.com
    model: str = "deepseek-v4-pro"                  # deepseek-chat / gpt-4o-mini
    ai_timeout: int = 30

    # 风险管理
    total_capital: float = 100_000.0              # 总资金（元）
    max_single_position_pct: float = 0.20         # 单只最大仓位比例
    max_drawdown_threshold: float = -0.10         # 回撤熔断线（-10%）
    risk_free_rate: float = 0.025                 # 无风险利率

    # 代理
    proxy: Optional[ProxyConfig] = None


# ══════════════════════════════════════════════════════════════════
#  风险管理层
# ══════════════════════════════════════════════════════════════════

@dataclass
class PositionAdvice:
    fund_code: str
    fund_name: str
    signal: str                    # 买入 / 分批买入 / 持有 / 减持 / 卖出
    kelly_fraction: float          # Kelly 仓位比例（已截断）
    suggested_amount: float        # 建议金额（元）
    suggested_shares: float        # 建议份额（估算）
    stop_loss_nav: float           # 止损净值
    take_profit_nav: float         # 止盈净值
    max_loss_amount: float         # 最大亏损金额（元）
    risk_reward_ratio: float       # 盈亏比
    fuse_triggered: bool           # 是否触发回撤熔断
    advice_text: str               # 人类可读建议


def _kelly_fraction(win_rate: float, win_loss_ratio: float) -> float:
    """
    Kelly 公式：f* = (b*p - q) / b
    b = 盈亏比, p = 胜率, q = 1-p
    """
    if win_loss_ratio <= 0 or not (0 < win_rate < 1):
        return 0.0
    b, p, q = win_loss_ratio, win_rate, 1 - win_rate
    f = (b * p - q) / b
    return max(0.0, min(f, 0.5))   # 截断至 [0, 50%]


def _estimate_win_rate(signal_score: int, momentum: int, rsi: float) -> float:
    """
    根据信号得分、动量、RSI 粗估历史胜率（用于 Kelly 估算）
    这是简化的启发式方法，非回测精算
    """
    base = 0.50
    base += signal_score * 0.03
    if momentum > 60:
        base += 0.05
    elif momentum < 40:
        base -= 0.05
    if not math.isnan(rsi):
        if rsi < 35:
            base += 0.05
        elif rsi > 70:
            base -= 0.05
    return max(0.30, min(0.75, base))


def calc_position_advice(
    result: Dict[str, Any],
    cfg: AgentConfig,
) -> PositionAdvice:
    """为单只基金计算仓位建议"""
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

    # ── 熔断检查 ──────────────────────────────────────────────────
    fuse = drawdown_cur / 100 < cfg.max_drawdown_threshold
    if fuse:
        return PositionAdvice(
            fund_code=code, fund_name=name, signal="卖出",
            kelly_fraction=0.0, suggested_amount=0.0, suggested_shares=0.0,
            stop_loss_nav=0.0, take_profit_nav=0.0, max_loss_amount=0.0,
            risk_reward_ratio=0.0, fuse_triggered=True,
            advice_text=f"⚠️ 熔断：当前回撤 {drawdown_cur}% 超过 {cfg.max_drawdown_threshold*100}% 阈值，建议全部止损",
        )

    # ── Kelly 仓位 ─────────────────────────────────────────────────
    win_rate = _estimate_win_rate(score, momentum, rsi)
    # 盈亏比：用夏普 / 波动率推断，保守取 1.5
    rr = 1.5 if math.isnan(sharpe) or sharpe <= 0 else max(1.0, min(sharpe * 0.8, 3.0))
    kelly = _kelly_fraction(win_rate, rr)

    # 根据操作信号再截断
    signal_cap = {
        "买入": 1.0, "分批买入": 0.6, "持有": 0.3,
        "观察": 0.1, "减持": 0.0, "卖出": 0.0,
    }
    kelly *= signal_cap.get(signal, 0.5)
    kelly = min(kelly, cfg.max_single_position_pct)

    # ── 金额 & 份额 ────────────────────────────────────────────────
    amount = round(cfg.total_capital * kelly, 2)
    shares = round(amount / nav, 2) if nav > 0 else 0.0

    # ── 止损止盈（基于波动率）──────────────────────────────────────
    daily_vol = (vol / 100 / math.sqrt(252)) if not math.isnan(vol) else 0.01
    stop_loss_pct  = max(0.05, daily_vol * 10)   # ≈ 10日波动
    take_profit_pct = stop_loss_pct * rr
    stop_loss_nav   = round(nav * (1 - stop_loss_pct), 4)
    take_profit_nav = round(nav * (1 + take_profit_pct), 4)
    max_loss = round(amount * stop_loss_pct, 2)

    # ── 建议文本 ──────────────────────────────────────────────────
    if signal in ("买入", "分批买入"):
        action = f"建议投入 {amount:,.0f} 元（约 {shares:.1f} 份）"
    elif signal == "持有":
        action = "继续持有，暂不加仓"
    elif signal in ("减持", "卖出"):
        action = "建议减持或止盈"
    else:
        action = "观察等待信号明确"

    advice_text = (
        f"{action}。止损 {stop_loss_nav}（-{stop_loss_pct*100:.1f}%），"
        f"目标 {take_profit_nav}（+{take_profit_pct*100:.1f}%），"
        f"盈亏比 1:{rr:.1f}，Kelly 仓位 {kelly*100:.1f}%"
    )

    return PositionAdvice(
        fund_code=code, fund_name=name, signal=signal,
        kelly_fraction=round(kelly, 4),
        suggested_amount=amount, suggested_shares=shares,
        stop_loss_nav=stop_loss_nav, take_profit_nav=take_profit_nav,
        max_loss_amount=max_loss, risk_reward_ratio=round(rr, 2),
        fuse_triggered=False, advice_text=advice_text,
    )


def calc_portfolio_correlation(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """计算组合内各基金的净值相关性矩阵（用于分散化评估）"""
    nav_dict: Dict[str, pd.Series] = {}
    for r in results:
        if "error" not in r and "_df" in r:
            df = r["_df"].set_index("date")["nav"]
            nav_dict[r["code"]] = df

    if len(nav_dict) < 2:
        return {"matrix": {}, "avg_corr": float("nan"), "warning": "样本不足"}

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

    warning = ""
    if not math.isnan(avg_corr):
        if avg_corr > 0.8:
            warning = "⚠️ 组合平均相关性过高（>0.8），分散化不足，建议降低同类基金权重"
        elif avg_corr < 0.3:
            warning = "✅ 组合分散化良好（平均相关性<0.3）"
        else:
            warning = "ℹ️ 组合相关性适中"

    return {"matrix": matrix, "avg_corr": avg_corr, "warning": warning}


# ══════════════════════════════════════════════════════════════════
#  AI 决策层（DeepSeek / OpenAI-compatible）
# ══════════════════════════════════════════════════════════════════

AGENT_SYSTEM_PROMPT = """你是一位专业的中国公募基金量化投资顾问。
你的任务是根据提供的技术指标数据，输出结构化的投资决策 JSON。

要求：
1. 只输出纯 JSON，不要 markdown 代码块，不要任何解释文字
2. JSON 结构严格遵循给定格式
3. 综合考虑：趋势（均线排列）、动量（RSI/MACD）、估值位置（布林带）、回踩信号
4. 对于债券型基金采用更保守的评分
5. 风险等级：1=极低，2=低，3=中，4=高，5=极高
"""

AGENT_USER_TEMPLATE = """请分析以下基金数据并给出投资决策：

基金：{name}（{code}）类型：{fund_type}
最新净值：{nav}（{date}）
今日估算涨幅：{gszzl}

技术指标：
- 均线趋势：{trend}  MA5={ma5}  MA20={ma20}  MA60={ma60}
- RSI(14)：{rsi}   MACD：{macd_cross}（DIF={macd_dif}）
- 布林带位置：{boll_pos}  带宽：{boll_bw}%
- 回踩信号：{pullback_summary}（得分 {pb_score}/10）
- 当前回撤：{cur_dd}%  最大回撤：{max_dd}%
- 年化波动率：{vol}%  夏普比率：{sharpe}
- 动量评分：{momentum}/100

近期收益：1周={r1w}%  1月={r1m}%  3月={r3m}%  6月={r6m}%

请输出如下 JSON（只输出 JSON，不要其他内容）：
{{
  "ai_signal": "买入|分批买入|持有|观察|减持|卖出",
  "ai_score": 整数(-5到5),
  "confidence": 0.0到1.0,
  "risk_level": 1到5,
  "key_factors": ["最多3条关键因素"],
  "short_term_view": "1-2句短期看法",
  "risk_warning": "1句风险提示"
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
        "max_tokens": 4000,          # ① 从 400 改为 4000，给思考模型留足 token
        "temperature": 0.1,
    }
    url = cfg.base_url.rstrip("/") + "/v1/chat/completions"
    resp = requests.post(url, headers=headers, json=payload, timeout=cfg.ai_timeout)
    resp.raise_for_status()

    raw = resp.json()
    choices = raw.get("choices") or []
    if not choices:
        raise ValueError(f"API 返回无 choices 字段: {raw}")

    message = choices[0].get("message", {})
    content = message.get("content") or ""
    content = content.strip()

    # ② 思考模型 content 为空时，从 reasoning_content 里提取 JSON
    if not content:
        reasoning = message.get("reasoning_content") or ""
        # 找最后一个完整的 {...} 块
        start = reasoning.rfind("{")
        end   = reasoning.rfind("}")
        if start != -1 and end != -1 and end > start:
            content = reasoning[start:end + 1]
        else:
            raise ValueError("content 与 reasoning_content 均无法提取 JSON")

    # 清理 markdown 包裹（兼容 Python 3.8）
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


def print_agent_report(results, positions, corr):
    """将量化数据 + AI 决策 + 仓位建议拼接为完整可读报告"""
    pos_map = {p.fund_code: p for p in positions}

    print("\n" + "═" * 70)
    print(f"  📋 Trading Agent 分析报告  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("═" * 70)

    for r in results:
        if "error" in r:
            print(f"\n  ⚠️  {r['code']} {r['name']} 数据异常，跳过")
            continue

        pos = pos_map.get(r["code"])
        ai = r.get("ai_decision", {})
        rt = r.get("realtime", {})

        # ── 标题行 ──────────────────────────────────────────────
        print(f"\n{'─' * 70}")
        q_sig = r["signal"]["signal"]
        ai_sig = ai.get("ai_signal", "—")
        print(f"  【{r['name']}】({r['code']}）  类型：{r['type']}")
        print(f"  量化信号：{q_sig}   AI信号：{ai_sig}   净值：{r['latest_nav']}（{r['latest_date']}）")

        # ── 实时估值 ─────────────────────────────────────────────
        if rt and "error" not in rt and rt.get("gszzl") is not None:
            tag = "盘中实时" if rt.get("is_trading") else "盘后参考"
            gszzl = rt["gszzl"]
            direction = "上涨" if gszzl > 0 else "下跌"
            print(
                f"  今日估算净值 {rt.get('gsz', '—')}，较昨日{direction} {abs(gszzl):.2f}%（{tag}，{rt.get('gztime', '')}）")

        # ── 近期表现 ─────────────────────────────────────────────
        ret = r["returns"]
        parts = []
        for label, key in [("近1周", "1w"), ("近1月", "1m"), ("近3月", "3m"), ("近6月", "6m")]:
            v = ret.get(key)
            if v is not None:
                sign = "+" if v >= 0 else ""
                parts.append(f"{label} {sign}{v:.2f}%")
        if parts:
            print(f"  收益表现：{'，'.join(parts)}")

        # ── 技术面摘要 ───────────────────────────────────────────
        ma = r["ma"]
        boll = r["bollinger"]
        rsi = r["rsi"]
        macd = r["macd"]
        pb = r["pullback"]
        dd = r["drawdown"]
        vol = r.get("volatility")
        sharpe = r.get("sharpe")

        rsi_str = f"RSI {rsi}（{'超买' if rsi > 70 else '超卖' if rsi < 30 else '中性'}）" if not math.isnan(
            rsi) else "RSI —"
        print(f"  技术面：{ma['trend']}，{rsi_str}，MACD {macd['cross']}，布林带{boll['position']}")
        print(f"  回踩信号：{pb['summary']}（得分 {pb['pullback_score']}/10）")
        print(f"  回撤：当前 {dd['current_drawdown']}%，历史最大 {dd['max_drawdown']}%"
              + (f"，年化波动率 {vol:.1f}%，夏普 {sharpe:.2f}" if vol and sharpe and not math.isnan(
            vol) and not math.isnan(sharpe) else ""))

        # ── AI 决策详情 ──────────────────────────────────────────
        if ai and "error" not in ai:
            conf_pct = int((ai.get("confidence", 0)) * 100)
            risk_lv = ai.get("risk_level", "—")
            factors = "、".join(ai.get("key_factors", []))
            view = ai.get("short_term_view", "")
            warning = ai.get("risk_warning", "")
            print(f"  AI研判（置信度{conf_pct}%，风险等级{risk_lv}/5）：")
            if factors:
                print(f"    关键因素：{factors}")
            if view:
                print(f"    短期看法：{view}")
            if warning:
                print(f"    风险提示：{warning}")
        elif ai.get("error"):
            print(f"  AI决策：获取失败（{ai['error']}）")

        # ── 仓位建议 ─────────────────────────────────────────────
        if pos:
            if pos.fuse_triggered:
                print(f"  ⛔ 仓位建议：{pos.advice_text}")
            else:
                kelly_pct = pos.kelly_fraction * 100
                print(f"  仓位建议：Kelly 仓位 {kelly_pct:.1f}%，{pos.advice_text}")

        # ── 预警 ─────────────────────────────────────────────────
        danger_alerts = [(lv, msg) for lv, msg in r["alerts"] if lv != "ok"]
        if danger_alerts:
            icons = {"danger": "🔴", "warning": "🟡", "caution": "🟠", "info": "🔵"}
            for lv, msg in danger_alerts:
                print(f"  {icons.get(lv, '•')} {msg}")

    # ── 组合总结 ─────────────────────────────────────────────────
    print(f"\n{'═' * 70}")
    print(f"  📐 组合总结")
    print(f"  平均相关系数 {corr['avg_corr']}：{corr['warning']}")
    buy_names = [r["name"] for r in results if "error" not in r and r["signal"]["signal"] in ("买入", "分批买入")]
    sell_names = [r["name"] for r in results if "error" not in r and r["signal"]["signal"] in ("减持", "卖出")]
    fuse_names = [p.fund_name for p in positions if p.fuse_triggered]
    if buy_names:
        print(f"  具备买入信号：{'、'.join(buy_names)}")
    if sell_names:
        print(f"  建议减持/卖出：{'、'.join(sell_names)}")
    if fuse_names:
        print(f"  ⛔ 回撤熔断触发：{'、'.join(fuse_names)}，建议止损离场")
    total_suggested = sum(p.suggested_amount for p in positions if not p.fuse_triggered)
    print(f"  本次建议总投入：¥{total_suggested:,.0f}")
    print("═" * 70 + "\n")


def export_dashboard_json(
    results: List[Dict[str, Any]],
    positions: List[PositionAdvice],
    portfolio_corr: Dict[str, Any],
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

            # 实时估值
            "realtime": {
                "gsz":        rt.get("gsz"),
                "gszzl":      rt.get("gszzl"),
                "gztime":     rt.get("gztime", ""),
                "is_trading": rt.get("is_trading", False),
            },

            # 收益
            "returns": r["returns"],

            # 技术指标摘要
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

            # 风险指标
            "risk": {
                "max_drawdown":     r["drawdown"]["max_drawdown"],
                "current_drawdown": r["drawdown"]["current_drawdown"],
                "volatility":       r.get("volatility"),
                "sharpe":           r.get("sharpe"),
                "momentum":         r["momentum"],
            },

            # 回踩信号
            "pullback": {
                "score":   r["pullback"]["pullback_score"],
                "summary": r["pullback"]["summary"],
                "near_ma": r["pullback"]["near_ma"],
                "deviation": r["pullback"]["current_deviation"],
            },

            # 量化信号（原有）
            "quant_signal": {
                "signal":  r["signal"]["signal"],
                "score":   r["signal"]["score"],
                "reasons": r["signal"]["reasons"],
            },

            # AI 决策
            "ai_decision": r.get("ai_decision", {}),

            # 风险管理 & 仓位
            "position": _safe(asdict(pos)) if pos else None,

            # 预警
            "alerts": r["alerts"],
        }))

    output = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "funds": funds_out,
        "portfolio": _safe({
            "total_capital": None,   # 脱敏，由前端用户自填
            "avg_correlation": portfolio_corr["avg_corr"],
            "correlation_warning": portfolio_corr["warning"],
            "correlation_matrix": portfolio_corr["matrix"],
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
    完整运行入口：数据采集 → 量化分析 → AI 决策 → 风险管理 → JSON 导出

    Args:
        cfg:        AgentConfig 配置
        fund_codes: 指定基金代码列表，None = 全部
        export_json: 是否导出看板 JSON
        json_file:  JSON 文件名
    """
    targets = [f for f in FUND_LIST if f["code"] in fund_codes] if fund_codes else FUND_LIST
    session = create_session(proxy=cfg.proxy)

    print(f"\n🤖 Trading Agent 启动  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"   模型：{cfg.model}  |  基金：{len(targets)} 只")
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

        # 3. AI 决策（并发，节约时间）
        if cfg.api_key:
            print("🧠 AI 决策推理中...")
            from concurrent.futures import ThreadPoolExecutor, as_completed
            ai_futures = {}
            with ThreadPoolExecutor(max_workers=4) as pool:
                for r in results:
                    if "error" not in r:
                        ai_futures[pool.submit(get_ai_decision, r, cfg)] = r["code"]

            for fut, code in [(f, c) for f, c in ai_futures.items()]:
                pass  # 等待完成

            for fut in ai_futures:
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
                        print(f"  {status} {code} → {sig}")
            print()

        # 4. 风险管理 & 仓位
        print("⚖️  风险管理计算...")
        positions = []
        for r in results:
            if "error" not in r:
                pos = calc_position_advice(r, cfg)
                positions.append(pos)
                fuse = "🔴熔断" if pos.fuse_triggered else f"Kelly={pos.kelly_fraction*100:.1f}%"
                print(f"  {r['code']} {r['name']}  {pos.signal}  {fuse}  建议¥{pos.suggested_amount:,.0f}")

        # 5. 组合相关性
        print("\n📐 计算组合相关性...")
        corr = calc_portfolio_correlation(results)
        print(f"  平均相关系数：{corr['avg_corr']}  {corr['warning']}")

        print_agent_report(results,positions, corr)
        # 6. 导出 JSON
        if export_json:
            export_dashboard_json(results, positions, corr, json_file)

        return results

    finally:
        session.close()


# ── 直接运行入口（python trading_agent.py）────────────────────────

if __name__ == "__main__":
    # ★ 在 AgentConfig 中已配置好 api_key / model，这里只调整运行参数
    config = AgentConfig()          # 使用 AgentConfig 中的默认值

    run_with_agent(
        cfg=config,
        fund_codes=None,            # None = 全部基金；指定则如 ["008706", "006075"]
        export_json=True,           # 是否生成 dashboard_data.json
        json_file="dashboard_data.json",
    )



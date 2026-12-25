"""Technical analysis agent: interprets deterministic indicator signals."""

from __future__ import annotations

from core.schemas import Claim, TechnicalSignals
from core.utils import clamp, fmt_pct
from tools.technical_indicators import compute_technical_snapshot
from agents.base import ResearchContext, stance_from_score, trace_output


def _tech_claim(ctx: ResearchContext, text: str, label: str, value: float | None, unit: str = "") -> Claim:
    citation = ctx.evidence.computed_citation(label, value, unit, period=ctx.as_of.isoformat(), formula="market data")
    return ctx.add_claim(
        Claim(text=text, claim_type="numeric", metric=label, value=value, unit=unit, citations=[citation], confidence=0.85)
    )


def run(ctx: ResearchContext) -> TechnicalSignals:
    with ctx.tracker.trace("technical", f"Compute technical signals for {ctx.ticker}") as trace:
        snapshot = compute_technical_snapshot(ctx.ticker, ctx.as_of)
        ctx.tracker.record_tool("get_technical_indicators")
        ctx.technical = snapshot
        indicators = snapshot.indicators
        score = snapshot.score or 50.0
        stance = stance_from_score(score)
        non_null = sum(1 for value in indicators.values() if value is not None)
        confidence = clamp(0.35 + non_null / max(len(indicators), 1) * 0.5)

        price = indicators.get("price")
        sma200 = indicators.get("sma_200")
        sma50 = indicators.get("sma_50")
        sma20 = indicators.get("sma_20")
        rsi = indicators.get("rsi_14")
        macd_hist = indicators.get("macd_hist")
        ret_3m = indicators.get("return_3m")
        ret_6m = indicators.get("return_6m")
        vol = indicators.get("volatility_1y")
        mdd = indicators.get("max_drawdown_1y")
        support = snapshot.support
        resistance = snapshot.resistance

        if price is not None and sma200 is not None:
            relation = "above" if price > sma200 else "below"
            _tech_claim(
                ctx,
                f"The share price of ${price:.2f} was {relation} its 200-day moving average of ${sma200:.2f}.",
                "Price vs 200DMA",
                price,
                "usd",
            )
        if sma20 is not None and sma50 is not None:
            _tech_claim(
                ctx,
                f"The 20-day moving average was ${sma20:.2f} versus a 50-day average of ${sma50:.2f}.",
                "SMA 20/50",
                sma20,
                "usd",
            )
        if rsi is not None:
            _tech_claim(ctx, f"RSI(14) was {rsi:.1f}.", "RSI (14)", rsi, "ratio")
        if macd_hist is not None:
            _tech_claim(ctx, f"MACD histogram was {macd_hist:.3f}.", "MACD Histogram", macd_hist, "ratio")
        if ret_6m is not None:
            _tech_claim(ctx, f"Six-month price momentum was {fmt_pct(ret_6m)}.", "6M Momentum", ret_6m, "pct")
        if vol is not None:
            _tech_claim(ctx, f"One-year annualized volatility was {fmt_pct(vol)}.", "Volatility (1Y)", vol, "pct")
        if mdd is not None:
            _tech_claim(ctx, f"Maximum drawdown over the past year was {fmt_pct(mdd)}.", "Max Drawdown (1Y)", mdd, "pct")

        indicators_md = "\n".join(
            f"- **{key.replace('_', ' ')}:** {value:,.4f}" if isinstance(value, (int, float)) else f"- **{key}:** n/a"
            for key, value in indicators.items()
            if key
            in (
                "price",
                "sma_20",
                "sma_50",
                "sma_200",
                "rsi_14",
                "macd",
                "macd_signal",
                "atr_14",
                "bollinger_upper",
                "bollinger_lower",
                "return_1m",
                "return_3m",
                "return_6m",
                "return_12m",
                "volatility_1y",
                "max_drawdown_1y",
                "volume_ratio",
                "support_20d",
                "resistance_20d",
            )
        )
        body = f"{snapshot.summary}\n\n"
        if support is not None and resistance is not None:
            body += (
                f"**Classification:** trend is {snapshot.trend}; momentum is {snapshot.momentum}; "
                f"volatility is {snapshot.volatility}; volume is {snapshot.volume_trend}.\n\n"
                f"### Indicator snapshot\n{indicators_md}\n\n"
                f"Support (20-day low) is ${support:.2f} and resistance (20-day high) is ${resistance:.2f}."
            )
        else:
            body += f"### Indicator snapshot\n{indicators_md}"
        ctx.add_section("technical", "Technical Analysis", body, [])
        ctx.assess(
            "Technical",
            stance,
            score,
            confidence,
            f"Trend/momentum/volume composite of {score:.0f}/100 from {non_null} indicators.",
        )
        trace_output(trace, f"Technical stance={stance}, score={score:.1f}.", indicators=non_null)
        return snapshot

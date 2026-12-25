"""Core primitives for the equity research system."""

from core.config import Settings, get_settings
from core.schemas import (
    Citation,
    Claim,
    DebateCritique,
    Financials,
    FundamentalMetrics,
    JudgeScore,
    NewsEvent,
    PeerComparison,
    ResearchReport,
    RiskItem,
    TechnicalSignals,
    Thesis,
)

__all__ = [
    "Settings",
    "get_settings",
    "Citation",
    "Claim",
    "DebateCritique",
    "Financials",
    "FundamentalMetrics",
    "JudgeScore",
    "NewsEvent",
    "PeerComparison",
    "ResearchReport",
    "RiskItem",
    "TechnicalSignals",
    "Thesis",
]

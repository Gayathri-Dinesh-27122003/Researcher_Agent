# All models used across agents, tools, and output in this project

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, validator


class Competitor(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    city: str
    address: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    rating: Optional[float] = None
    review_count: Optional[int] = None
    price_range: Optional[str] = None
    services_offered: List[str] = Field(default_factory=list)
    source: Optional[str] = None
    sources: List[str] = Field(default_factory=list)
    source_url: Optional[str] = None
    trust_score: int = 0
    relevance_score: int = 0
    competitor_type: Optional[str] = None
    sentiment: Optional[str] = None
    notes: Optional[str] = None
    enriched: bool = True
    whatsapp_number: Optional[str] = None
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    quote_only: bool = False
    includes: List[str] = Field(default_factory=list)
    is_sponsored: bool = False
    years_in_business: Optional[int] = None
    primary_service_focus: Optional[str] = None

class Review(BaseModel):
    model_config = ConfigDict(extra="ignore")

    planner_name: str
    reviewer: Optional[str] = None
    rating: Optional[float] = None
    text: Optional[str] = None
    platform: Optional[str] = None
    date: Optional[str] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    days_old: Optional[int] = None
    business_names_mentioned: List[str] = Field(default_factory=list)
    pricing_figures: List[str] = Field(default_factory=list)
    sentiment: Optional[str] = None
    pain_points_mentioned: List[str] = Field(default_factory=list)
    direct_signal: Optional[str] = None
    relevance_score: int = 0


class PricingPackage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    planner_name: str
    package_name: Optional[str] = None
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    currency: str = "INR"
    includes: List[str] = Field(default_factory=list)
    source: Optional[str] = None


class ResearchTask(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str
    agent: str
    query: str
    focus: Optional[str] = None
    city: Optional[str] = None
    platform: Optional[str] = None
    subreddits: List[str] = Field(default_factory=list)
    max_results: int = 10


class ResearchInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    business_type: str
    city: str


class ResearchContext(BaseModel):
    model_config = ConfigDict(extra="ignore")

    business_type: str
    city: str
    search_queries: List[str] = Field(default_factory=list)
    subreddits: List[str] = Field(default_factory=list)
    directory_platform: Optional[str] = None
    pricing_terms: List[str] = Field(default_factory=list)
    pain_points: List[str] = Field(default_factory=list)
    known_competitors: List[str] = Field(default_factory=list)


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str
    agent: str
    status: str  # e.g. "success", "error", "partial"
    data: List[Competitor] = Field(default_factory=list)
    reviews: List[Review] = Field(default_factory=list)
    switching_signals: List[dict] = Field(default_factory=list)
    pricing_summary: Optional[dict] = None
    error_message: Optional[str] = None
    result_count: int = 0

    @validator("result_count", always=True)
    def sync_result_count(cls, v, values):
        data = values.get("data")
        if data:
            return len(data)
        reviews = values.get("reviews")
        if reviews is not None:
            return len(reviews)
        return v


class AnalystOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str  # "ready" | "needs_more_data" | "insufficient_data"
    confidence_score: float = 0.0
    competitor_count: int = 0
    top_competitors: List[Competitor] = Field(default_factory=list)
    pricing_tiers: dict | None = None
    market_gaps: List[str] = Field(default_factory=list)
    customer_sentiment: dict = Field(default_factory=dict)
    switching_reasons: List[str] = Field(default_factory=list)
    missing_data: List[str] = Field(default_factory=list)
    gap_tasks: List[ResearchTask] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    message: Optional[str] = None

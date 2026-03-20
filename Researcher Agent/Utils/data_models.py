# All models used across agents, tools, and output in this project

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, validator


class WeddingPlanner(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    city: str
    phone: Optional[str] = None
    website: Optional[str] = None
    rating: Optional[float] = None
    review_count: Optional[int] = None
    price_range: Optional[str] = None
    services_offered: List[str] = Field(default_factory=list)
    source: Optional[str] = None
    source_url: Optional[str] = None


class Review(BaseModel):
    model_config = ConfigDict(extra="ignore")

    planner_name: str
    reviewer: Optional[str] = None
    rating: Optional[float] = None
    text: Optional[str] = None
    platform: Optional[str] = None
    date: Optional[str] = None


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
    max_results: int = 10


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    task_id: str
    agent: str
    status: str  # e.g. "success", "error", "partial"
    data: List[WeddingPlanner] = Field(default_factory=list)
    error_message: Optional[str] = None
    result_count: int = 0

    @validator("result_count", always=True)
    def sync_result_count(cls, v, values):
        data = values.get("data")
        if data is not None:
            return len(data)
        return v


class FinalReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    total_planners_found: int = 0
    cities_covered: List[str] = Field(default_factory=list)
    planners: List[WeddingPlanner] = Field(default_factory=list)
    key_insights: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)

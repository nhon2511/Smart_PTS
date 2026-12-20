"""Pydantic schemas for Smart-PTS FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RankTestsRequest(BaseModel):
    commit_sha: str
    changed_files: list[str] = Field(default_factory=list)
    lines_added: int = 0
    lines_deleted: int = 0
    is_config_changed: bool = False
    test_ids: list[str]
    top_k_frac: float = Field(default=1.0, gt=0.0, le=1.0)


class RankedTestItem(BaseModel):
    test_id: str
    fail_prob: float
    rank: int
    selected: bool


class RankTestsResponse(BaseModel):
    commit_sha: str
    model_used: str
    total_tests: int
    selected_tests: int
    ranked_tests: list[RankedTestItem]


class TestOutcomeItem(BaseModel):
    test_id: str
    status: Literal["pass", "fail", "skip"]
    duration_ms: float = 0.0
    error_hash: str | None = None


class ReportResultsRequest(BaseModel):
    commit_sha: str
    author: str = "ci"
    changed_files: list[str] = Field(default_factory=list)
    lines_added: int = 0
    lines_deleted: int = 0
    is_config_changed: bool = False
    outcomes: list[TestOutcomeItem]


class ReportResultsResponse(BaseModel):
    status: str
    recorded_runs: int


class FlakyTestItem(BaseModel):
    test_id: str
    runs_considered: int
    flips: int
    flakiness_score: float
    fail_rate_30d: float


class MetricsSummaryResponse(BaseModel):
    total_commits: int
    total_test_cases: int
    total_test_runs: int
    overall_fail_rate: float
    model_loaded: str


class ModelVersionEntry(BaseModel):
    version: str
    trained_at: str
    best_model: str
    top_k_frac: float
    split_sizes: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = Field(default_factory=dict)

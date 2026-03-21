from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from Config.config import OPENAI_API_KEY
from Tools.reddit_tool import search_reddit
from Utils.data_models import AgentResult, ResearchContext, ResearchTask, Review
from Utils.logger import get_logger, log_agent_result


logger = get_logger("reddit_agent")

_GENERIC_BAD_NAMES = {
	"my friend",
	"this place",
	"that place",
	"their place",
	"someone",
	"shop",
	"store",
	"business",
	"company",
	"service",
	"they",
	"them",
	"guy",
	"guys",
}


def _to_days_old(date_str: str | None) -> int | None:
	if not date_str:
		return None
	for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z"):
		try:
			dt = datetime.strptime(date_str, fmt)
			if dt.tzinfo is None:
				dt = dt.replace(tzinfo=timezone.utc)
			now = datetime.now(timezone.utc)
			delta = now - dt.astimezone(timezone.utc)
			return max(0, delta.days)
		except ValueError:
			continue
	return None


def _truncate_for_llm(raw_results: list[Review]) -> list[dict[str, Any]]:
	trimmed: list[dict[str, Any]] = []
	for item in raw_results:
		text = (item.text or "")[:1000]
		trimmed.append(
			{
				"reviewer": item.reviewer,
				"platform": item.platform,
				"date": item.date,
				"days_old": _to_days_old(item.date),
				"text": text,
			}
		)
	return trimmed


def _validate_business_name(name: str) -> bool:
	candidate = (name or "").strip().lower()
	if len(candidate) < 3:
		return False
	if candidate in _GENERIC_BAD_NAMES:
		return False
	return True


def _fetch(task: ResearchTask, context: ResearchContext, time_filter: str = "all") -> list[Review]:
	subreddits = context.subreddits or ["all"]
	results = search_reddit(
		query=task.query,
		city=context.city,
		subreddits=subreddits,
		max_results=task.max_results,
		time_filter=time_filter,
	)
	if not results and "all" not in [s.lower() for s in subreddits]:
		logger.warning("No subreddit posts found for %s, retrying fetch via r/all.", subreddits)
		results = search_reddit(
			query=f"{task.query} {context.city}",
			city=context.city,
			subreddits=["all"],
			max_results=task.max_results,
			time_filter=time_filter,
		)
	return results


def _merge_reviews(raw: list[Review], llm_rows: list[dict[str, Any]]) -> list[Review]:
	merged: list[Review] = []
	for index, raw_item in enumerate(raw):
		row = llm_rows[index] if index < len(llm_rows) and isinstance(llm_rows[index], dict) else {}
		names = [name for name in row.get("business_names_mentioned", []) if _validate_business_name(str(name))]
		pricing = [str(p) for p in row.get("pricing_figures", [])]
		pain_points = [str(p) for p in row.get("pain_points_mentioned", [])]

		raw_item.business_names_mentioned = names
		raw_item.pricing_figures = pricing
		raw_item.sentiment = str(row.get("sentiment", "")).lower() or None
		raw_item.pain_points_mentioned = pain_points
		raw_item.direct_signal = row.get("direct_signal")
		raw_item.relevance_score = max(1, min(int(row.get("relevance_score", 5) or 5), 10))
		raw_item.days_old = _to_days_old(raw_item.date)
		merged.append(raw_item)

	return merged


def _enrich(raw_results: list[Review], context: ResearchContext) -> tuple[list[Review], bool]:
	if not raw_results:
		return [], True
	if not OPENAI_API_KEY:
		for row in raw_results:
			row.relevance_score = row.relevance_score or 4
			row.days_old = _to_days_old(row.date)
		return raw_results, False

	client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)
	payload = _truncate_for_llm(raw_results)

	system_prompt = (
		"You analyze unstructured Reddit customer discussions for market research. "
		"Return ONLY JSON array with one object per input row in the same order."
	)
	human_prompt = (
		f"Business type: {context.business_type}\n"
		f"City: {context.city}\n"
		f"Pricing terms to watch for: {context.pricing_terms}\n"
		f"Pain points to look for: {context.pain_points}\n"
		f"Known competitors: {context.known_competitors}\n\n"
		"For each row return keys: business_names_mentioned (list), pricing_figures (list), sentiment "
		"(positive|negative|mixed), pain_points_mentioned (list), direct_signal "
		"(recommendation|warning|neutral), relevance_score (1-10).\n\n"
		f"Raw Reddit data:\n{json.dumps(payload, ensure_ascii=False)}"
	)

	try:
		response = client.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
		rows = json.loads(response.content)
		if not isinstance(rows, list):
			raise ValueError("LLM enrichment output is not a list")
		return _merge_reviews(raw_results, rows), True
	except Exception as exc:
		logger.warning("reddit_agent enrichment failed: %s", exc)
		for row in raw_results:
			row.relevance_score = row.relevance_score or 4
			row.days_old = _to_days_old(row.date)
		return raw_results, False


def _reflect(enriched_results: list[Review]) -> list[str]:
	issues: list[str] = []
	if len(enriched_results) < 3:
		issues.append("too_few_results")

	if enriched_results:
		no_names = [r for r in enriched_results if not r.business_names_mentioned]
		if len(no_names) == len(enriched_results):
			issues.append("no_competitors_named")

		all_old = [r for r in enriched_results if r.days_old is not None and r.days_old > 730]
		if len(all_old) == len(enriched_results):
			issues.append("results_too_old")

	return issues


def _extract_switching_reasons(reviews: list[Review], context: ResearchContext) -> list[dict[str, str]]:
	if not reviews or not OPENAI_API_KEY:
		return []

	client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)
	payload = _truncate_for_llm(reviews)

	system_prompt = "Extract switching behavior from customer discussions. Return only JSON array."
	human_prompt = (
		"Look for posts where someone says they LEFT one business for another. "
		"Extract objects with keys: old_business, new_business, reason_for_switching.\n"
		f"Business type: {context.business_type}; city: {context.city}.\n"
		f"Data: {json.dumps(payload, ensure_ascii=False)}"
	)

	try:
		response = client.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
		parsed = json.loads(response.content)
		if isinstance(parsed, list):
			return [item for item in parsed if isinstance(item, dict)]
		return []
	except Exception as exc:
		logger.warning("switching reason extraction failed: %s", exc)
		return []


def _package(
	task: ResearchTask,
	reviews: list[Review],
	status: str,
	switching_signals: list[dict[str, str]],
	error_message: str | None = None,
) -> AgentResult:
	return AgentResult(
		task_id=task.task_id,
		agent=task.agent,
		status=status,
		reviews=reviews,
		switching_signals=switching_signals,
		error_message=error_message,
	)


def run(task: ResearchTask, context: ResearchContext) -> AgentResult:
	"""Reddit agent pattern: fetch -> enrich -> reflect -> package."""
	raw = _fetch(task, context, time_filter="all")
	if not raw:
		result = _package(
			task=task,
			reviews=[],
			status="no_results",
			switching_signals=[],
			error_message="reddit tool returned no results",
		)
		log_agent_result(logger, result)
		logger.info(
			"[reddit_agent] task=%s | query=\"%s\" | found=0 | enriched=0 | status=%s",
			task.task_id,
			task.query,
			result.status,
		)
		return result

	enriched, enrichment_ok = _enrich(raw, context)
	issues = _reflect(enriched)
	status = "success" if not issues else "low_confidence"

	if issues:
		retry_query = task.query
		retry_subreddits = list(context.subreddits)
		time_filter = "all"

		if "too_few_results" in issues and "all" not in [s.lower() for s in retry_subreddits]:
			retry_subreddits.append("all")
		if "no_competitors_named" in issues:
			retry_query = f"recommend {context.business_type} {context.city}"
		if "results_too_old" in issues:
			time_filter = "year"

		retry_context = context.model_copy(update={"subreddits": retry_subreddits})
		retry_task = task.model_copy(update={"query": retry_query})
		retry_raw = _fetch(retry_task, retry_context, time_filter=time_filter)
		if retry_raw:
			retry_enriched, retry_ok = _enrich(retry_raw, retry_context)
			retry_issues = _reflect(retry_enriched)
			if len(retry_issues) <= len(issues):
				enriched = retry_enriched
				enrichment_ok = retry_ok
				issues = retry_issues
				status = "success" if not issues else "low_confidence"

	if not enrichment_ok and status == "success":
		status = "partial"

	switching_signals = _extract_switching_reasons(enriched, context)

	error_message = None
	if issues:
		error_message = f"quality_issues={','.join(issues)}"
	if not enrichment_ok:
		error_message = f"{error_message + ' | ' if error_message else ''}enriched=False"

	result = _package(
		task=task,
		reviews=enriched,
		status=status,
		switching_signals=switching_signals,
		error_message=error_message,
	)
	log_agent_result(logger, result)
	logger.info(
		"[reddit_agent] task=%s | query=\"%s\" | found=%s | enriched=%s | status=%s",
		task.task_id,
		task.query,
		len(raw),
		sum(1 for item in enriched if item.relevance_score > 0),
		result.status,
	)
	return result


def run_reddit_agent(query: str, city: str, subreddits: list[str], max_results: int) -> list[Review]:
	"""Backward-compatible wrapper for older orchestrator flow."""
	task = ResearchTask(task_id="reddit_legacy", agent="reddit", query=query, max_results=max_results)
	context = ResearchContext(business_type=query, city=city, subreddits=subreddits)
	result = run(task=task, context=context)
	return result.reviews

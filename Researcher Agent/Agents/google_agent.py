from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from Config.config import OPENAI_API_KEY
from Tools.google_search_tool import search_competitors
from Utils.data_models import AgentResult, Competitor, ResearchContext, ResearchTask
from Utils.logger import get_logger, log_agent_result


logger = get_logger("google_agent")


def _fetch(task: ResearchTask, context: ResearchContext) -> list[Competitor]:
	return search_competitors(query=task.query, city=context.city, max_results=task.max_results)


def _validate_score(competitor: Competitor) -> Competitor:
	competitor.relevance_score = max(1, min(int(competitor.relevance_score or 1), 10))
	if not competitor.website and not competitor.phone:
		competitor.relevance_score = min(competitor.relevance_score, 5)
	return competitor


def _merge_raw_and_enriched(raw_items: list[Competitor], enriched_items: list[dict[str, Any]]) -> list[Competitor]:
	merged: list[Competitor] = []
	for raw_item in raw_items:
		match = None
		for candidate in enriched_items:
			if str(candidate.get("name", "")).strip().lower() == raw_item.name.strip().lower():
				match = candidate
				break

		if match:
			raw_item.price_range = match.get("price_range") or raw_item.price_range
			raw_item.relevance_score = int(match.get("relevance_score") or raw_item.relevance_score or 0)
			raw_item.competitor_type = match.get("competitor_type") or raw_item.competitor_type
			raw_item.sentiment = match.get("sentiment") or raw_item.sentiment
			raw_item.notes = match.get("notes") or raw_item.notes
			raw_item.enriched = True
		merged.append(_validate_score(raw_item))

	return merged


def _enrich(raw_results: list[Competitor], context: ResearchContext) -> tuple[list[Competitor], bool]:
	if not raw_results:
		return [], True
	if not OPENAI_API_KEY:
		for item in raw_results:
			item.enriched = False
			item.relevance_score = item.relevance_score or 3
		return [_validate_score(item) for item in raw_results], False

	model = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)

	raw_payload = [item.model_dump() for item in raw_results]
	system_prompt = (
		"You are analysing raw Google search results for market research. "
		"Return ONLY valid JSON array of objects."
	)
	human_prompt = (
		f"Business type: {context.business_type}\n"
		f"City: {context.city}\n"
		f"Pricing terms to watch for: {context.pricing_terms}\n"
		f"Pain points to look for: {context.pain_points}\n\n"
		"For each result return keys: name, price_range, competitor_type, relevance_score, sentiment, notes. "
		"relevance_score must be an integer 1-10.\n\n"
		f"Raw results:\n{json.dumps(raw_payload, ensure_ascii=False)}"
	)

	try:
		response = model.invoke(
			[
				SystemMessage(content=system_prompt),
				HumanMessage(content=human_prompt),
			]
		)
		parsed = json.loads(response.content)
		if not isinstance(parsed, list):
			raise ValueError("LLM response is not a list")
		return _merge_raw_and_enriched(raw_results, parsed), True
	except Exception as exc:
		logger.warning("google_agent enrichment failed: %s", exc)
		for item in raw_results:
			item.enriched = False
			item.relevance_score = item.relevance_score or 3
		return [_validate_score(item) for item in raw_results], False


def _reflect(enriched_results: list[Competitor]) -> list[str]:
	issues: list[str] = []
	if len(enriched_results) < 5:
		issues.append("too_few_results")

	if enriched_results:
		low_relevance = [r for r in enriched_results if int(r.relevance_score or 0) < 4]
		if len(low_relevance) > len(enriched_results) / 2:
			issues.append("low_relevance")

	missing_pricing = [r for r in enriched_results if not r.price_range]
	if enriched_results and len(missing_pricing) == len(enriched_results):
		issues.append("no_pricing_found")

	return issues


def _retry_query(original_query: str, issues: list[str]) -> str:
	query = original_query.strip()
	if "too_few_results" in issues:
		query = f"best {query}"
	if "no_pricing_found" in issues:
		query = f"{query} pricing packages cost"
	if "low_relevance" in issues:
		query = f"{query} official website reviews"
	return query


def _package(task: ResearchTask, results: list[Competitor], status: str, error_message: str | None = None) -> AgentResult:
	return AgentResult(
		task_id=task.task_id,
		agent=task.agent,
		status=status,
		data=results,
		error_message=error_message,
	)


def run(task: ResearchTask, context: ResearchContext) -> AgentResult:
	"""Google agent pattern: fetch -> enrich -> reflect -> package."""
	raw_results = _fetch(task, context)
	if not raw_results:
		result = _package(task=task, results=[], status="no_results", error_message="google tool returned no results")
		log_agent_result(logger, result)
		logger.info(
			"[google_agent] task=%s | query=\"%s\" | found=0 | enriched=0 | status=%s",
			task.task_id,
			task.query,
			result.status,
		)
		return result

	enriched, enrichment_ok = _enrich(raw_results, context)
	issues = _reflect(enriched)
	status = "success" if not issues else "low_confidence"

	if issues:
		retry_task = task.model_copy(update={"query": _retry_query(task.query, issues)})
		retry_raw = _fetch(retry_task, context)
		if retry_raw:
			retry_enriched, retry_enrichment_ok = _enrich(retry_raw, context)
			retry_issues = _reflect(retry_enriched)
			if len(retry_issues) <= len(issues):
				enriched = retry_enriched
				enrichment_ok = retry_enrichment_ok
				issues = retry_issues
				status = "success" if not retry_issues else "low_confidence"

	if not enrichment_ok and status == "success":
		status = "partial"

	error_message = None
	if issues:
		error_message = f"quality_issues={','.join(issues)}"
	if not enrichment_ok:
		error_message = f"{error_message + ' | ' if error_message else ''}enriched=False"

	result = _package(task=task, results=enriched, status=status, error_message=error_message)
	log_agent_result(logger, result)
	logger.info(
		"[google_agent] task=%s | query=\"%s\" | found=%s | enriched=%s | status=%s",
		task.task_id,
		task.query,
		len(raw_results),
		sum(1 for item in enriched if item.enriched),
		result.status,
	)
	return result


def run_google_agent(query: str, city: str, max_results: int) -> list[Competitor]:
	"""Backward-compatible wrapper for older orchestrator flow."""
	task = ResearchTask(task_id="google_legacy", agent="google", query=query, max_results=max_results)
	context = ResearchContext(business_type=query, city=city)
	result = run(task=task, context=context)
	return result.data

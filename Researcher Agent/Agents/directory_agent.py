from __future__ import annotations

import json
import statistics
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from Config.config import OPENAI_API_KEY
from Tools.directory_tool import search_directory
from Utils.data_models import AgentResult, Competitor, ResearchContext, ResearchTask
from Utils.logger import get_logger, log_agent_result


# Directory agent - fetches via directory_tool, cleans contact info and
# normalises pricing data using LLM enrichment
# Key outputs: verified phone numbers, normalised INR pricing, pricing summary
# Pattern: fetch -> enrich -> reflect -> package (same as all scraper agents)

logger = get_logger("directory_agent")

_FALLBACK_PLATFORM = {
	"zomato": "justdial",
	"practo": "justdial",
	"sulekha": "justdial",
	"wedmegood": "justdial",
	"justdial": "sulekha",
}


def _select_platform(task: ResearchTask, context: ResearchContext) -> str:
	return (task.platform or context.directory_platform or "justdial").strip().lower()


def _verify_city(result: Competitor, target_city: str) -> bool:
	if not result.city:
		return False
	return target_city.strip().lower() in result.city.lower()


def _extract_price_bounds(raw: str | None) -> tuple[float | None, float | None, bool]:
	if not raw:
		return None, None, False
	text = raw.lower()
	if "call" in text and "quote" in text:
		return None, None, True

	values: list[float] = []
	number = ""
	for char in text:
		if char.isdigit() or char == ".":
			number += char
		elif number:
			try:
				values.append(float(number))
			except ValueError:
				pass
			number = ""
	if number:
		try:
			values.append(float(number))
		except ValueError:
			pass

	if not values:
		return None, None, False
	if "starting" in text or "from" in text:
		return min(values), None, False
	if len(values) == 1:
		return values[0], None, False
	return min(values), max(values), False


def _clean_phone(phone: str | None) -> str | None:
	if not phone:
		return None
	digits = "".join(ch for ch in phone if ch.isdigit())
	if len(digits) >= 10:
		return digits[-10:]
	return None


def _fetch(task: ResearchTask, context: ResearchContext) -> tuple[list[Competitor], str, bool]:
	platform = _select_platform(task, context)
	city = task.city or context.city
	results = search_directory(query=task.query, city=city, platform=platform, max_results=task.max_results)
	used_fallback = False

	if not results:
		fallback = _FALLBACK_PLATFORM.get(platform, "justdial")
		logger.warning("Primary platform %s returned no results/blocked. Trying fallback %s.", platform, fallback)
		results = search_directory(query=task.query, city=city, platform=fallback, max_results=task.max_results)
		platform = fallback
		used_fallback = True

	return results, platform, used_fallback


def _merge(raw_results: list[Competitor], llm_rows: list[dict[str, Any]], target_city: str) -> list[Competitor]:
	out: list[Competitor] = []
	for idx, raw in enumerate(raw_results):
		row = llm_rows[idx] if idx < len(llm_rows) and isinstance(llm_rows[idx], dict) else {}

		raw.phone = _clean_phone(row.get("phone") or raw.phone)
		raw.whatsapp_number = _clean_phone(row.get("whatsapp_number"))
		raw.website = row.get("website") or raw.website
		raw.price_range = row.get("price_range") or raw.price_range

		llm_min = row.get("price_min")
		llm_max = row.get("price_max")
		if llm_min is not None:
			try:
				raw.price_min = float(llm_min)
			except (TypeError, ValueError):
				pass
		if llm_max is not None:
			try:
				raw.price_max = float(llm_max)
			except (TypeError, ValueError):
				pass

		if raw.price_min is None and raw.price_max is None:
			guess_min, guess_max, quote_only = _extract_price_bounds(raw.price_range)
			raw.price_min = guess_min
			raw.price_max = guess_max
			raw.quote_only = bool(row.get("quote_only", False) or quote_only)
		else:
			raw.quote_only = bool(row.get("quote_only", False))

		raw.includes = [str(x) for x in row.get("includes", []) if str(x).strip()]
		raw.competitor_type = row.get("competitor_type") or raw.competitor_type
		raw.primary_service_focus = row.get("primary_service_focus") or raw.primary_service_focus
		raw.relevance_score = max(1, min(int(row.get("relevance_score", raw.relevance_score or 5)), 10))
		raw.is_sponsored = bool(row.get("is_sponsored", False))
		raw.enriched = bool(row.get("enriched", True))

		years = row.get("years_in_business")
		if years is not None:
			try:
				raw.years_in_business = int(years)
			except (TypeError, ValueError):
				pass

		if not _verify_city(raw, target_city):
			raw.notes = (raw.notes + " | " if raw.notes else "") + "city_mismatch"

		out.append(raw)

	return out


def _enrich(raw_results: list[Competitor], context: ResearchContext) -> tuple[list[Competitor], bool]:
	if not raw_results:
		return [], True
	if not OPENAI_API_KEY:
		for item in raw_results:
			item.phone = _clean_phone(item.phone)
			item.enriched = False
			item.relevance_score = item.relevance_score or 4
			if item.price_min is None and item.price_max is None:
				item.price_min, item.price_max, item.quote_only = _extract_price_bounds(item.price_range)
		return raw_results, False

	client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)
	payload = [r.model_dump() for r in raw_results]

	system_prompt = (
		"You clean and normalize directory listing data for market research. "
		"Return ONLY JSON array in same order as input rows."
	)
	human_prompt = (
		f"Business type: {context.business_type}\n"
		f"City: {context.city}\n\n"
		"For each listing clean and return keys: phone, whatsapp_number, website, price_range, "
		"price_min, price_max, quote_only, includes, competitor_type, years_in_business, "
		"primary_service_focus, relevance_score (1-10), is_sponsored, enriched.\n\n"
		f"Raw directory data:\n{json.dumps(payload, ensure_ascii=False)}"
	)

	try:
		resp = client.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
		parsed = json.loads(resp.content)
		if not isinstance(parsed, list):
			raise ValueError("LLM enrichment output is not a list")
		return _merge(raw_results, parsed, context.city), True
	except Exception as exc:
		logger.warning("directory_agent enrichment failed: %s", exc)
		for item in raw_results:
			item.phone = _clean_phone(item.phone)
			item.enriched = False
			item.relevance_score = item.relevance_score or 4
			if item.price_min is None and item.price_max is None:
				item.price_min, item.price_max, item.quote_only = _extract_price_bounds(item.price_range)
			if not _verify_city(item, context.city):
				item.notes = (item.notes + " | " if item.notes else "") + "city_mismatch"
		return raw_results, False


def _reflect(enriched_results: list[Competitor], task: ResearchTask, target_city: str) -> list[str]:
	issues: list[str] = []
	if len(enriched_results) < 8:
		issues.append("too_few_listings")

	if enriched_results:
		no_phone = [r for r in enriched_results if not r.phone]
		if len(no_phone) > len(enriched_results) * 0.7:
			issues.append("missing_phone_numbers")

		no_pricing = [r for r in enriched_results if r.price_min is None]
		if len(no_pricing) == len(enriched_results):
			issues.append("no_pricing_found")

		wrong_city = [r for r in enriched_results if not _verify_city(r, target_city)]
		if len(wrong_city) > len(enriched_results) * 0.5:
			issues.append("wrong_city_results")

	return issues


def _analyse_pricing(enriched_results: list[Competitor]) -> dict[str, float | int] | None:
	prices = [float(r.price_min) for r in enriched_results if r.price_min is not None]
	if not prices:
		return None

	return {
		"lowest": min(prices),
		"highest": max(prices),
		"average": sum(prices) / len(prices),
		"median": statistics.median(prices),
		"quote_only_count": len([r for r in enriched_results if r.quote_only]),
		"sample_size": len(prices),
	}


def _package(
	task: ResearchTask,
	results: list[Competitor],
	status: str,
	pricing_summary: dict[str, float | int] | None,
	error_message: str | None = None,
) -> AgentResult:
	return AgentResult(
		task_id=task.task_id,
		agent=task.agent,
		status=status,
		data=results,
		pricing_summary=pricing_summary,
		error_message=error_message,
	)


def run(task: ResearchTask, context: ResearchContext) -> AgentResult:
	"""Directory agent pattern: fetch -> enrich -> reflect -> package."""
	raw, used_platform, used_fallback = _fetch(task, context)
	if not raw:
		result = _package(
			task=task,
			results=[],
			status="no_results",
			pricing_summary=None,
			error_message="directory tool returned no results",
		)
		log_agent_result(logger, result)
		logger.info(
			"[directory_agent] task=%s | query=\"%s\" | found=0 | enriched=0 | status=%s",
			task.task_id,
			task.query,
			result.status,
		)
		return result

	enriched, enrichment_ok = _enrich(raw, context)
	issues = _reflect(enriched, task, context.city)
	status = "success" if not issues else "low_confidence"

	if issues:
		retry_query = task.query
		retry_platform = used_platform
		retry_city = context.city

		if "too_few_listings" in issues:
			retry_platform = _FALLBACK_PLATFORM.get(used_platform, "justdial")
		if "missing_phone_numbers" in issues and used_platform != "justdial":
			retry_platform = "justdial"
		if "no_pricing_found" in issues:
			retry_query = f"{retry_query} packages rates cost"
		if "wrong_city_results" in issues:
			retry_query = f"{retry_query} {context.city}"

		retry_task = task.model_copy(update={"query": retry_query, "platform": retry_platform, "city": retry_city})
		retry_raw, _, _ = _fetch(retry_task, context)
		if retry_raw:
			retry_enriched, retry_ok = _enrich(retry_raw, context)
			retry_issues = _reflect(retry_enriched, retry_task, context.city)
			if len(retry_issues) <= len(issues):
				enriched = retry_enriched
				enrichment_ok = retry_ok
				issues = retry_issues
				status = "success" if not issues else "low_confidence"

	pricing_summary = _analyse_pricing(enriched)

	error_parts: list[str] = []
	if used_fallback:
		error_parts.append("primary_platform_fallback_used")
	if issues:
		error_parts.append(f"quality_issues={','.join(issues)}")
	if not enrichment_ok:
		error_parts.append("enriched=False")
	if not pricing_summary:
		error_parts.append("pricing_summary=None")
	error_message = " | ".join(error_parts) if error_parts else None

	result = _package(
		task=task,
		results=enriched,
		status=status,
		pricing_summary=pricing_summary,
		error_message=error_message,
	)
	log_agent_result(logger, result)
	logger.info(
		"[directory_agent] task=%s | query=\"%s\" | found=%s | enriched=%s | status=%s",
		task.task_id,
		task.query,
		len(raw),
		sum(1 for item in enriched if item.enriched),
		result.status,
	)
	return result

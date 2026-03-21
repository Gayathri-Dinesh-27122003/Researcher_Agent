from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from Config.config import MAX_REFLECTION_ROUNDS, OPENAI_API_KEY
from Utils.data_models import AgentResult, AnalystOutput, Competitor, ResearchContext, ResearchTask
from Utils.deduplicator import deduplicate_competitors
from Utils.logger import get_logger


# Analyst agent - receives all four agents' outputs, merges, deduplicates,
# analyses patterns, reflects on gaps, triggers re-search if needed
# Core pattern: merge -> deduplicate -> analyse -> reflect -> package
# This is the only agent that can send work back for a second round

logger = get_logger("analyst_agent")


def _merge(all_results: list[AgentResult]) -> dict[str, list]:
	competitors: list[Competitor] = []
	reviews: list = []
	switching_signals: list[dict] = []
	pricing_summaries: list[dict] = []

	for result in all_results:
		if result.status in ["success", "partial", "low_confidence"]:
			competitors.extend(result.data or [])
			reviews.extend(result.reviews or [])
			switching_signals.extend(result.switching_signals or [])
			if result.pricing_summary:
				pricing_summaries.append(result.pricing_summary)

	return {
		"competitors": competitors,
		"reviews": reviews,
		"switching_signals": switching_signals,
		"pricing_summaries": pricing_summaries,
	}


def _extract_switching_reasons(merged: dict[str, list]) -> list[str]:
	reasons: list[str] = []
	seen: set[str] = set()

	for signal in merged.get("switching_signals", []):
		reason = str(signal.get("reason_for_switching", "")).strip()
		if reason and reason.lower() not in seen:
			reasons.append(reason)
			seen.add(reason.lower())

	for review in merged.get("reviews", []):
		direct = (getattr(review, "direct_signal", "") or "").lower()
		text = (getattr(review, "text", "") or "")[:240]
		if direct in {"warning", "recommendation"} and text:
			normalized = text.strip().lower()
			if normalized not in seen:
				reasons.append(text.strip())
				seen.add(normalized)

	return reasons[:25]


def _pricing_tiers(deduped: list[Competitor]) -> dict | None:
	mins = [float(c.price_min) for c in deduped if c.price_min is not None]
	if not mins:
		return None

	sorted_prices = sorted(mins)
	mid = len(sorted_prices) // 2
	median = sorted_prices[mid]

	budget_max = median * 0.8
	premium_min = median * 1.2

	return {
		"budget": {"max": budget_max},
		"mid": {"min": budget_max, "max": premium_min},
		"premium": {"min": premium_min},
		"sample_size": len(sorted_prices),
	}


def _default_analysis(deduped: list[Competitor], merged: dict[str, list], context: ResearchContext) -> dict:
	top = sorted(deduped, key=lambda c: c.relevance_score, reverse=True)[:5]
	missing = []
	if len(deduped) < 10:
		missing.append("Need more unique competitor records")
	if not _pricing_tiers(deduped):
		missing.append("Need more pricing data")

	return {
		"confidence_score": 5.0,
		"top_competitors": [c.model_dump() for c in top],
		"pricing_tiers": _pricing_tiers(deduped),
		"market_gaps": ["Insufficient data for robust gap detection"],
		"customer_sentiment": {"summary": "Mixed", "sample_size": len(merged.get("reviews", []))},
		"switching_reasons": _extract_switching_reasons(merged),
		"missing_data": missing,
		"suggested_queries": [
			f"top {context.business_type} {context.city}",
			f"{context.business_type} near me {context.city}",
		],
	}


def _analyse(deduped: list[Competitor], merged: dict[str, list], context: ResearchContext) -> dict:
	if not OPENAI_API_KEY:
		return _default_analysis(deduped, merged, context)

	client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)
	payload = {
		"competitors": [c.model_dump() for c in deduped],
		"reviews": [r.model_dump() for r in merged.get("reviews", [])[:120]],
		"switching_signals": merged.get("switching_signals", [])[:80],
		"pricing_summaries": merged.get("pricing_summaries", []),
	}

	system_prompt = (
		"You are a senior market research analyst. Return ONLY valid JSON with keys: "
		"confidence_score, top_competitors, pricing_tiers, market_gaps, customer_sentiment, "
		"switching_reasons, missing_data, suggested_queries."
	)
	human_prompt = (
		f"Business type: {context.business_type}\n"
		f"City: {context.city}\n"
		f"Google competitors count: {len([c for c in deduped if c.source == 'google'])}\n"
		f"Reddit reviews count: {len([r for r in merged.get('reviews', []) if (getattr(r, 'platform', '') or '').lower() == 'reddit'])}\n"
		f"YouTube rows count: {len([r for r in merged.get('reviews', []) if (getattr(r, 'platform', '') or '').lower() == 'youtube'])}\n"
		f"Directory competitors count: {len([c for c in deduped if (c.source or '').lower() in {'justdial','sulekha','wedmegood','zomato','practo'}])}\n"
		f"Deduplicated competitor count: {len(deduped)}\n\n"
		f"Data: {json.dumps(payload, ensure_ascii=False)}"
	)

	def invoke(strict: bool = False) -> dict:
		strict_prefix = "Return ONLY valid JSON. No markdown, no prose. " if strict else ""
		resp = client.invoke(
			[
				SystemMessage(content=strict_prefix + system_prompt),
				HumanMessage(content=human_prompt),
			]
		)
		parsed = json.loads(resp.content)
		if not isinstance(parsed, dict):
			raise ValueError("Analysis output must be JSON object")
		return parsed

	try:
		return invoke(strict=False)
	except Exception:
		try:
			return invoke(strict=True)
		except Exception as exc:
			logger.warning("analyst analysis failed, using default fallback: %s", exc)
			return _default_analysis(deduped, merged, context)


def _reflect(analysis: dict, deduped: list[Competitor], context: ResearchContext) -> list[dict]:
	gaps: list[dict] = []
	confidence = float(analysis.get("confidence_score", 0) or 0)
	missing_data = analysis.get("missing_data", []) or []

	if confidence < 7:
		for item in missing_data:
			gaps.append({"type": "missing_data", "action": "targeted_search", "detail": str(item)})

	if len(deduped) < 15:
		gaps.append(
			{
				"type": "insufficient_competitors",
				"action": "broaden_search",
				"suggested_queries": [
					f"top {context.business_type} {context.city}",
					f"{context.business_type} near me {context.city}",
				],
			}
		)

	if not analysis.get("pricing_tiers"):
		gaps.append(
			{
				"type": "missing_pricing_tiers",
				"action": "targeted_search",
				"suggested_queries": [
					f"{context.business_type} {context.city} price packages",
					f"how much does {context.business_type} cost {context.city}",
				],
			}
		)

	if not analysis.get("market_gaps"):
		gaps.append(
			{
				"type": "no_gaps_identified",
				"action": "sentiment_search",
				"suggested_queries": [
					f"{context.business_type} {context.city} problems complaints",
					f"bad {context.business_type} experience {context.city}",
				],
			}
		)

	return gaps


def _build_gap_tasks(gaps: list[dict], context: ResearchContext, start_index: int = 1) -> list[ResearchTask]:
	tasks: list[ResearchTask] = []
	idx = start_index
	for gap in gaps:
		queries = gap.get("suggested_queries", []) or []
		for query in queries:
			if len(tasks) >= 8:
				return tasks
			tasks.append(
				ResearchTask(
					task_id=f"gap_{idx}",
					agent="google",
					query=query,
					city=context.city,
					max_results=10,
				)
			)
			idx += 1
	return tasks


def _package(
	status: str,
	analysis: dict,
	deduped: list[Competitor],
	gap_tasks: list[ResearchTask],
	sources_used: list[str],
	message: str | None = None,
) -> AnalystOutput:
	top_rows = analysis.get("top_competitors", []) or []
	top_competitors: list[Competitor] = []
	for row in top_rows:
		if isinstance(row, dict):
			try:
				top_competitors.append(Competitor(**row))
			except Exception:
				continue

	return AnalystOutput(
		status=status,
		confidence_score=float(analysis.get("confidence_score", 0) or 0),
		competitor_count=len(deduped),
		top_competitors=top_competitors,
		pricing_tiers=analysis.get("pricing_tiers"),
		market_gaps=[str(x) for x in (analysis.get("market_gaps", []) or [])],
		customer_sentiment=analysis.get("customer_sentiment", {}) or {},
		switching_reasons=[str(x) for x in (analysis.get("switching_reasons", []) or [])],
		missing_data=[str(x) for x in (analysis.get("missing_data", []) or [])],
		gap_tasks=gap_tasks,
		sources_used=sources_used,
		message=message,
	)


def run(all_results: list[AgentResult], context: ResearchContext) -> AnalystOutput:
	merged = _merge(all_results)
	if not merged["competitors"] and not merged["reviews"]:
		return AnalystOutput(
			status="insufficient_data",
			confidence_score=0,
			competitor_count=0,
			top_competitors=[],
			pricing_tiers=None,
			market_gaps=[],
			customer_sentiment={},
			switching_reasons=[],
			missing_data=["All source agents returned empty or failed"],
			gap_tasks=[],
			sources_used=[],
			message="research could not be completed",
		)

	deduped = deduplicate_competitors(merged["competitors"])
	sources_used = sorted({(c.source or "unknown") for c in deduped})

	analysis = _analyse(deduped, merged, context)
	analysis["switching_reasons"] = _extract_switching_reasons(merged)

	rounds = 0
	gaps = _reflect(analysis, deduped, context)
	while gaps and rounds < MAX_REFLECTION_ROUNDS:
		rounds += 1
		logger.info("[analyst] Found %s gaps at round %s", len(gaps), rounds)
		gap_tasks = _build_gap_tasks(gaps, context, start_index=rounds * 10)
		if not gap_tasks:
			break

		if rounds >= MAX_REFLECTION_ROUNDS:
			break

		# Reflection loop in this phase only plans re-search tasks; execution happens upstream.
		return _package(
			status="needs_more_data",
			analysis=analysis,
			deduped=deduped,
			gap_tasks=gap_tasks,
			sources_used=sources_used,
		)

	if gaps and rounds >= MAX_REFLECTION_ROUNDS:
		logger.info("[analyst] Reflection loop reached max rounds; proceeding with current confidence")

	final_status = "ready"
	if float(analysis.get("confidence_score", 0) or 0) < 6:
		final_status = "ready"

	return _package(
		status=final_status,
		analysis=analysis,
		deduped=deduped,
		gap_tasks=[],
		sources_used=sources_used,
	)

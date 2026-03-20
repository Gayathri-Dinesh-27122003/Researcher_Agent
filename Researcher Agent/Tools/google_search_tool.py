# Tool layer — no LLM logic here, only raw API calls and parsing
# Returns list[WeddingPlanner] so google_agent.py can use results directly

from __future__ import annotations

import time
from typing import Any

import requests

from Config.config import MAX_RESULTS_PER_SOURCE, SERPAPI_KEY
from Utils.data_models import WeddingPlanner
from Utils.logger import get_logger


logger = get_logger("google_search_tool")
SERPAPI_ENDPOINT = "https://serpapi.com/search.json"


def _to_float(value: Any) -> float | None:
	if value is None:
		return None
	try:
		return float(str(value).replace(",", "").strip())
	except (TypeError, ValueError):
		return None


def _to_int(value: Any) -> int | None:
	if value is None:
		return None
	try:
		return int(float(str(value).replace(",", "").strip()))
	except (TypeError, ValueError):
		return None


def _call_serpapi(params: dict[str, Any], retry_on_rate_limit: bool = True) -> dict[str, Any]:
	"""Call SerpAPI and retry once if rate-limited."""
	try:
		response = requests.get(SERPAPI_ENDPOINT, params=params, timeout=20)
	except requests.RequestException as exc:
		logger.error("SerpAPI request failed: %s", exc)
		return {}

	if response.status_code == 429 and retry_on_rate_limit:
		logger.warning("SerpAPI rate limit hit. Retrying once in 2 seconds.")
		time.sleep(2)
		return _call_serpapi(params, retry_on_rate_limit=False)

	try:
		payload = response.json()
	except ValueError:
		logger.error("SerpAPI returned non-JSON response with status: %s", response.status_code)
		return {}

	api_error = str(payload.get("error", ""))
	if api_error:
		if "rate limit" in api_error.lower() and retry_on_rate_limit:
			logger.warning("SerpAPI rate limit error: %s. Retrying once in 2 seconds.", api_error)
			time.sleep(2)
			return _call_serpapi(params, retry_on_rate_limit=False)
		logger.error("SerpAPI error: %s", api_error)
		return {}

	if response.status_code >= 400:
		logger.error("SerpAPI HTTP error: %s", response.status_code)
		return {}

	return payload


def _search_google(query: str, max_results: int) -> dict[str, Any]:
	params = {
		"engine": "google",
		"q": query,
		"api_key": SERPAPI_KEY,
		"num": max_results,
	}
	return _call_serpapi(params)


def _search_google_maps(query: str, city: str, max_results: int) -> dict[str, Any]:
	params = {
		"engine": "google_maps",
		"q": f"{query} in {city}",
		"api_key": SERPAPI_KEY,
		"type": "search",
	}
	payload = _call_serpapi(params)

	# Keep list size bounded at the tool layer.
	if payload.get("local_results") and isinstance(payload["local_results"], list):
		payload["local_results"] = payload["local_results"][:max_results]
	return payload


def _parse_results(
	organic_response: dict[str, Any],
	maps_response: dict[str, Any],
	city: str,
	max_results: int,
) -> list[WeddingPlanner]:
	planners: list[WeddingPlanner] = []
	seen: set[str] = set()

	for item in organic_response.get("organic_results", []):
		if not isinstance(item, dict):
			continue
		name = item.get("title")
		if not name:
			continue

		source_url = item.get("link") or ""
		dedupe_key = f"{name.strip().lower()}|{source_url.strip().lower()}"
		if dedupe_key in seen:
			continue
		seen.add(dedupe_key)

		snippet = item.get("snippet")
		planners.append(
			WeddingPlanner(
				name=name,
				city=city,
				website=item.get("link"),
				services_offered=[snippet] if snippet else [],
				source="google",
				source_url=source_url or None,
			)
		)

	local_results = maps_response.get("local_results", [])
	if not local_results and isinstance(maps_response.get("places_results"), list):
		local_results = maps_response["places_results"]

	for item in local_results:
		if not isinstance(item, dict):
			continue
		name = item.get("title")
		if not name:
			continue

		source_url = item.get("website") or item.get("link") or ""
		dedupe_key = f"{name.strip().lower()}|{source_url.strip().lower()}"
		if dedupe_key in seen:
			continue
		seen.add(dedupe_key)

		address = item.get("address") or ""
		rating = item.get("rating")
		reviews = item.get("reviews")

		planners.append(
			WeddingPlanner(
				name=name,
				city=address or city,
				phone=item.get("phone"),
				website=item.get("website") or item.get("link"),
				rating=_to_float(rating),
				review_count=_to_int(reviews),
				source="google",
				source_url=source_url or None,
			)
		)

	return planners[:max_results]


def search_wedding_planners(query: str, city: str, max_results: int) -> list[WeddingPlanner]:
	"""Search wedding planners via Google + Google Maps SerpAPI engines."""
	if not SERPAPI_KEY:
		logger.error("SERPAPI_KEY is missing. Add it to your .env file.")
		return []

	result_limit = max(1, min(max_results, MAX_RESULTS_PER_SOURCE))

	organic_response = _search_google(query, result_limit)
	maps_response = _search_google_maps(query, city, result_limit)

	if not organic_response and not maps_response:
		logger.warning("No response data returned for query='%s' city='%s'.", query, city)
		return []

	planners = _parse_results(
		organic_response=organic_response,
		maps_response=maps_response,
		city=city,
		max_results=result_limit,
	)

	if not planners:
		logger.warning("No wedding planner results found for query='%s' city='%s'.", query, city)
		return []

	logger.info("Found %s results for query='%s' city='%s'.", len(planners), query, city)
	return planners

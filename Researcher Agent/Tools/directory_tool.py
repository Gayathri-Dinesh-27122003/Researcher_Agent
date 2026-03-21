# Tool layer - no LLM logic, only scraping and parsing
# Sources: JustDial, Sulekha, WedMeGood, Zomato, Practo
# Priority data: phone numbers, addresses, pricing, ratings
# Returns list[Competitor] for directory agents to use

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from Config.config import MAX_RESULTS_PER_SOURCE
from Utils.data_models import Competitor
from Utils.logger import get_logger


logger = get_logger("directory_tool")

HEADERS = {
	"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
	"Accept-Language": "en-IN,en;q=0.9",
	"Accept": "text/html,application/xhtml+xml",
}

ALTERNATE_HEADERS = {
	"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_0) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
	"Accept-Language": "en-IN,en;q=0.9",
	"Accept": "text/html,application/xhtml+xml",
}

ZOMATO_URL = "https://www.zomato.com/{city}/restaurants"
PRACTO_URL = "https://www.practo.com/{city}/doctors"

SUPPORTED_PLATFORMS = {"justdial", "sulekha", "wedmegood", "zomato", "practo"}


def _normalize_city(city: str) -> str:
	return city.strip().lower().replace(" ", "-")


def _normalize_query(query: str) -> str:
	return query.strip().lower().replace(" ", "-")


def _safe_float(value: str | None) -> float | None:
	if not value:
		return None
	match = re.search(r"\d+(?:\.\d+)?", value)
	if not match:
		return None
	try:
		return float(match.group(0))
	except ValueError:
		return None


def _safe_int(value: str | None) -> int | None:
	if not value:
		return None
	digits = re.sub(r"[^0-9]", "", value)
	if not digits:
		return None
	try:
		return int(digits)
	except ValueError:
		return None


def _save_raw(html: str, filename: str) -> None:
	"""Persist raw html for selector debugging and offline re-parsing."""
	out_dir = Path("Output/raw_html")
	out_dir.mkdir(parents=True, exist_ok=True)
	target = out_dir / filename
	target.write_text(html or "", encoding="utf-8")


def _fetch_url(url: str) -> str:
	"""Fetch one page with timeout and a single 403 retry using alternate headers."""
	try:
		response = requests.get(url, headers=HEADERS, timeout=10)
	except requests.exceptions.Timeout:
		logger.warning("Timeout fetching %s", url)
		return ""
	except requests.RequestException as exc:
		logger.warning("Request failed for %s: %s", url, exc)
		return ""

	if response.status_code == 403:
		logger.warning("403 blocked at %s; retrying once with alternate headers.", url)
		time.sleep(5)
		try:
			retry = requests.get(url, headers=ALTERNATE_HEADERS, timeout=10)
			if retry.status_code >= 400:
				logger.warning("Retry failed for %s with status %s", url, retry.status_code)
				return ""
			return retry.text
		except requests.RequestException as exc:
			logger.warning("Retry request failed for %s: %s", url, exc)
			return ""

	if response.status_code >= 400:
		logger.warning("HTTP %s from %s", response.status_code, url)
		return ""

	return response.text


def _fetch_justdial(query: str, city: str) -> tuple[str, str]:
	"""Fetch JustDial html, falling back to mobile html if desktop returns empty/noise."""
	query_slug = _normalize_query(query or "business")
	city_slug = _normalize_city(city)
	desktop_url = f"https://www.justdial.com/{city_slug}/{query_slug}"
	mobile_url = f"https://m.justdial.com/{city_slug}/{query_slug}"

	html = _fetch_url(desktop_url)
	time.sleep(2)

	if not html or len(html.strip()) < 300:
		logger.warning("JustDial desktop html empty/suspicious for %s; trying mobile.", city)
		mobile_html = _fetch_url(mobile_url)
		time.sleep(2)
		return mobile_html, mobile_url

	return html, desktop_url


def _fetch_sulekha(query: str, city: str) -> tuple[str, str]:
	query_slug = _normalize_query(query or "services")
	city_slug = _normalize_city(city)
	url = f"https://www.sulekha.com/{query_slug}/{city_slug}"
	html = _fetch_url(url)
	time.sleep(2)
	return html, url


def _fetch_wedmegood(query: str, city: str) -> tuple[str, str]:
	query_slug = _normalize_query(query or "services")
	city_slug = _normalize_city(city)
	url = f"https://www.wedmegood.com/search/{query_slug}/{city_slug}"
	html = _fetch_url(url)
	time.sleep(2)
	return html, url


def _fetch_zomato(query: str, city: str) -> tuple[str, str]:
	city_slug = _normalize_city(city)
	url = f"https://www.zomato.com/{city_slug}/search?q={query.strip().replace(' ', '%20')}"
	html = _fetch_url(url)
	time.sleep(2)
	return html, url


def _fetch_practo(query: str, city: str) -> tuple[str, str]:
	query_slug = _normalize_query(query or "doctors")
	city_slug = _normalize_city(city)
	url = f"https://www.practo.com/{city_slug}/{query_slug}"
	html = _fetch_url(url)
	time.sleep(2)
	return html, url


def _extract_text(node: Any, selector: str, fallback: str = "unknown") -> str:
	selected = node.select_one(selector) if node else None
	return selected.get_text(strip=True) if selected else fallback


def _extract_services_from_text(value: str) -> list[str]:
	if not value or value == "unknown":
		return []
	raw_parts = re.split(r"[,|/]", value)
	return [part.strip() for part in raw_parts if part.strip()]


def _reveal_phone_with_selenium(profile_url: str) -> str:
	"""Fallback reveal step when numbers are hidden in JS-only flows."""
	if not profile_url:
		return "requires_manual_lookup"

	try:
		from selenium import webdriver
		from selenium.webdriver.chrome.options import Options
		from selenium.webdriver.common.by import By
	except Exception:
		logger.warning("Selenium not available; phone lookup left for manual check.")
		return "requires_manual_lookup"

	options = Options()
	options.add_argument("--headless")
	options.add_argument("--no-sandbox")
	options.add_argument("--disable-dev-shm-usage")

	driver = None
	try:
		driver = webdriver.Chrome(options=options)
		driver.get(profile_url)
		time.sleep(2)

		for button_selector in [
			"button[aria-label*='Phone']",
			"button[data-action*='phone']",
			".get-phone",
		]:
			buttons = driver.find_elements(By.CSS_SELECTOR, button_selector)
			if buttons:
				buttons[0].click()
				time.sleep(1)
				break

		text = driver.page_source
		match = re.search(r"(\+?\d[\d\s\-]{8,}\d)", text)
		return match.group(1).strip() if match else "requires_manual_lookup"
	except Exception as exc:
		logger.warning("Selenium phone reveal failed for %s: %s", profile_url, exc)
		return "requires_manual_lookup"
	finally:
		if driver:
			driver.quit()


def _parse_results(
	raw_html: str,
	source: str,
	city: str,
	page_url: str,
	max_results: int,
) -> list[Competitor]:
	"""Convert one source html payload into Competitor records."""
	if not raw_html:
		return []

	soup = BeautifulSoup(raw_html, "html.parser")
	competitors: list[Competitor] = []

	if source == "justdial":
		cards = soup.select("li.resultbox, .resultbox, .store-details, .jd-list")
		if not cards:
			cards = soup.select(".jsx-row")

		for card in cards[:max_results]:
			name = _extract_text(card, ".jsx-business-name")
			address = _extract_text(card, ".cont-dtls-addr")
			phone = _extract_text(card, ".tel-number")
			rating_text = _extract_text(card, ".star-rating", fallback="")
			votes_text = _extract_text(card, ".votes-text", fallback="")
			services_text = _extract_text(card, ".jsx-business-category", fallback="")

			profile_anchor = card.select_one("a")
			source_url = urljoin(page_url, profile_anchor.get("href", "")) if profile_anchor else page_url

			if phone in {"unknown", "", "show number", "get phone number"}:
				phone = _reveal_phone_with_selenium(source_url)

			competitors.append(
				Competitor(
					name=name,
					city=city,
					phone=phone if phone and phone != "unknown" else "requires_manual_lookup",
					rating=_safe_float(rating_text),
					review_count=_safe_int(votes_text),
					services_offered=_extract_services_from_text(services_text),
					source="justdial",
					source_url=source_url,
				)
			)

	elif source == "sulekha":
		cards = soup.select(".listing-card, .service-listing, .business-card")
		for card in cards[:max_results]:
			name = _extract_text(card, ".business-name")
			address = _extract_text(card, ".business-address")
			phone = _extract_text(card, ".contact-number", fallback="requires_manual_lookup")
			rating_text = _extract_text(card, ".rating-value", fallback="")

			service_nodes = card.select(".service-list li")
			services = [node.get_text(strip=True) for node in service_nodes if node.get_text(strip=True)]

			profile_anchor = card.select_one("a")
			source_url = urljoin(page_url, profile_anchor.get("href", "")) if profile_anchor else page_url

			competitors.append(
				Competitor(
					name=name,
					city=address if address != "unknown" else city,
					phone=phone,
					rating=_safe_float(rating_text),
					services_offered=services,
					source="sulekha",
					source_url=source_url,
				)
			)

	elif source == "wedmegood":
		cards = soup.select(".vendor-card, .vendor-item, .search-vendor-card")
		for card in cards[:max_results]:
			name = _extract_text(card, ".vendor-name")
			location = _extract_text(card, ".vendor-location")
			price = _extract_text(card, ".vendor-price", fallback="")
			rating_text = _extract_text(card, ".vendor-rating", fallback="")
			reviews_text = _extract_text(card, ".vendor-reviews", fallback="")

			contact_value = _extract_text(card, ".vendor-contact", fallback="requires_manual_lookup")
			phone = "requires_manual_lookup" if contact_value == "unknown" else contact_value

			profile_anchor = card.select_one("a")
			source_url = urljoin(page_url, profile_anchor.get("href", "")) if profile_anchor else page_url

			competitors.append(
				Competitor(
					name=name,
					city=location if location != "unknown" else city,
					phone=phone,
					rating=_safe_float(rating_text),
					review_count=_safe_int(reviews_text),
					price_range=price or None,
					source="wedmegood",
					source_url=source_url,
				)
			)

	elif source == "zomato":
		cards = soup.select(".search-card, .restaurant, .sc-1mo3ldo-0")
		for card in cards[:max_results]:
			name = _extract_text(card, ".restaurant-name, .res_name, h4")
			location = _extract_text(card, ".restaurant-location, .res_loc, .sc-clNaTc")
			rating_text = _extract_text(card, ".rating, .rating-value, .sc-1q7bklc-1", fallback="")
			price_text = _extract_text(card, ".price-range, .res-price, .sc-17hyc2s-1", fallback="")

			profile_anchor = card.select_one("a")
			source_url = urljoin(page_url, profile_anchor.get("href", "")) if profile_anchor else page_url

			competitors.append(
				Competitor(
					name=name,
					city=location if location != "unknown" else city,
					rating=_safe_float(rating_text),
					price_range=price_text or None,
					source="zomato",
					source_url=source_url,
				)
			)

	elif source == "practo":
		cards = soup.select(".doctor-card, .listing-doctor-card, .u-border-general--bottom")
		for card in cards[:max_results]:
			name = _extract_text(card, ".doctor-name, h2, h3")
			location = _extract_text(card, ".c-locality, .u-bold")
			services_text = _extract_text(card, ".speciality, .u-d-inlineblock", fallback="")

			profile_anchor = card.select_one("a")
			source_url = urljoin(page_url, profile_anchor.get("href", "")) if profile_anchor else page_url

			competitors.append(
				Competitor(
					name=name,
					city=location if location != "unknown" else city,
					services_offered=_extract_services_from_text(services_text),
					source="practo",
					source_url=source_url,
				)
			)

	cleaned = [planner for planner in competitors if planner.name and planner.name != "unknown"]
	return cleaned[:max_results]


def search_directory(query: str, city: str, platform: str, max_results: int) -> list[Competitor]:
	"""Primary entrypoint for platform-specific directory scraping."""
	city_name = city.strip()
	platform_name = (platform or "").strip().lower()

	if platform_name not in SUPPORTED_PLATFORMS:
		logger.warning("Unsupported platform '%s'. Supported: %s", platform_name, sorted(SUPPORTED_PLATFORMS))
		return []

	result_limit = max(1, min(max_results, MAX_RESULTS_PER_SOURCE))

	fetchers = {
		"justdial": _fetch_justdial,
		"sulekha": _fetch_sulekha,
		"wedmegood": _fetch_wedmegood,
		"zomato": _fetch_zomato,
		"practo": _fetch_practo,
	}

	try:
		html, url = fetchers[platform_name](query=query, city=city_name)
		_save_raw(html, f"{platform_name}_{_normalize_city(city_name)}.html")
		results = _parse_results(
			raw_html=html,
			source=platform_name,
			city=city_name,
			page_url=url,
			max_results=result_limit,
		)
	except Exception as exc:
		logger.warning("%s scrape failed for city=%s: %s", platform_name, city_name, exc)
		return []

	if not results:
		logger.warning("No directory records found for query='%s' city='%s' platform='%s'.", query, city_name, platform_name)
		return []

	logger.info("Collected %s directory records for city='%s' platform='%s'.", len(results), city_name, platform_name)
	return results[:result_limit]

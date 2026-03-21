from __future__ import annotations

import re
from urllib.parse import urlparse

from Utils.data_models import Competitor
from Utils.logger import get_logger


logger = get_logger("deduplicator")

try:
	from rapidfuzz import fuzz
	_HAS_RAPIDFUZZ = True
except ImportError:
	fuzz = None  # type: ignore[assignment]
	_HAS_RAPIDFUZZ = False


MERGE_THRESHOLD = 75.0
GENERIC_NAMES = {"unknown", "n/a", "business", "company", "shop", "store", "service", "services"}
SOURCE_PRIORITY = ["justdial", "sulekha", "wedmegood", "zomato", "practo", "google", "youtube", "reddit"]


def _norm_text(value: str | None) -> str:
	return (value or "").strip().lower()


def _name_key(name: str) -> str:
	cleaned = "".join(ch for ch in _norm_text(name) if ch.isalnum() or ch.isspace())
	return " ".join(cleaned.split())


def _clean_phone(value: str | None) -> str:
	if not value:
		return ""
	digits = re.sub(r"\D", "", value)
	return digits[-10:] if len(digits) >= 10 else ""


def _extract_domain(url: str | None) -> str:
	if not url:
		return ""
	text = url.strip()
	if not text:
		return ""
	if not text.startswith(("http://", "https://")):
		text = f"https://{text}"
	try:
		netloc = urlparse(text).netloc.lower().strip()
		netloc = netloc[4:] if netloc.startswith("www.") else netloc
		return netloc
	except Exception:
		return ""


def _source_rank(source: str | None) -> int:
	if not source:
		return 99
	try:
		return SOURCE_PRIORITY.index(source.lower())
	except ValueError:
		return 99


def _completeness_score(item: Competitor) -> int:
	return sum(
		1
		for field in [item.phone, item.website, item.price_min, item.rating, item.address]
		if field is not None and field != ""
	)


def _similarity_score(a: Competitor, b: Competitor) -> float:
	# Fallback path when rapidfuzz is unavailable.
	if not _HAS_RAPIDFUZZ:
		return 100.0 if _name_key(a.name) == _name_key(b.name) else 0.0

	weighted_score = 0.0
	weight_sum = 0.0

	name_score = float(fuzz.token_sort_ratio(_norm_text(a.name), _norm_text(b.name)))
	weighted_score += name_score * 0.6
	weight_sum += 0.6

	phone_a = _clean_phone(a.phone)
	phone_b = _clean_phone(b.phone)
	if phone_a and phone_b:
		phone_score = 100.0 if phone_a == phone_b else 0.0
		weighted_score += phone_score * 0.3
		weight_sum += 0.3

	domain_a = _extract_domain(a.website)
	domain_b = _extract_domain(b.website)
	if domain_a and domain_b:
		domain_score = 100.0 if domain_a == domain_b else 0.0
		weighted_score += domain_score * 0.1
		weight_sum += 0.1

	if weight_sum == 0:
		return 0.0
	return weighted_score / weight_sum


def _group_by_similarity(competitors: list[Competitor]) -> list[list[Competitor]]:
	n = len(competitors)
	parent = list(range(n))

	def find(x: int) -> int:
		while parent[x] != x:
			parent[x] = parent[parent[x]]
			x = parent[x]
		return x

	def union(x: int, y: int) -> None:
		parent[find(x)] = find(y)

	for i in range(n):
		for j in range(i + 1, n):
			score = _similarity_score(competitors[i], competitors[j])
			if score > MERGE_THRESHOLD:
				union(i, j)

	grouped: dict[int, list[Competitor]] = {}
	for idx in range(n):
		root = find(idx)
		grouped.setdefault(root, []).append(competitors[idx])

	return list(grouped.values())


def _merge_group(group: list[Competitor]) -> Competitor:
	primary = max(group, key=_completeness_score)
	sorted_group = sorted(group, key=lambda c: _source_rank(c.source))

	for record in sorted_group:
		if not primary.phone and record.phone:
			primary.phone = record.phone
		if not primary.website and record.website:
			primary.website = record.website
		if primary.price_min is None and record.price_min is not None:
			primary.price_min = record.price_min
		if primary.price_max is None and record.price_max is not None:
			primary.price_max = record.price_max
		if not primary.price_range and record.price_range:
			primary.price_range = record.price_range
		if not primary.address and record.address:
			primary.address = record.address
		if not primary.whatsapp_number and record.whatsapp_number:
			primary.whatsapp_number = record.whatsapp_number
		if primary.review_count is None and record.review_count is not None:
			primary.review_count = record.review_count

	all_services: list[str] = []
	for c in group:
		all_services.extend(c.services_offered)
	primary.services_offered = list(dict.fromkeys([s for s in all_services if s]))

	ratings = [r.rating for r in group if r.rating is not None]
	if ratings:
		primary.rating = round(sum(ratings) / len(ratings), 1)

	all_sources = sorted({c.source for c in group if c.source})
	primary.sources = all_sources
	primary.trust_score = min(len(all_sources) * 25, 100)

	primary.relevance_score = max((c.relevance_score for c in group), default=primary.relevance_score)
	primary.quote_only = any(c.quote_only for c in group)
	primary.is_sponsored = any(c.is_sponsored for c in group)

	logger.info(
		"[deduplicator] Merged: %s -> %s | trust_score=%s | sources=%s",
		" + ".join([f'\"{g.name}\"' for g in group]),
		f'\"{primary.name}\"',
		primary.trust_score,
		primary.sources,
	)
	return primary


def _validate(merged: list[Competitor]) -> list[Competitor]:
	if not merged:
		return []

	valid: list[Competitor] = []
	for item in merged:
		name = (item.name or "").strip()
		if len(name) < 3:
			logger.warning("[deduplicator] Dropping record with invalid name: %s", item)
			continue
		if name.lower() in GENERIC_NAMES:
			logger.warning("[deduplicator] Dropping generic name: %s", name)
			continue

		if item.phone:
			digits = _clean_phone(item.phone)
			if not digits:
				item.phone = None
			else:
				item.phone = digits

		valid.append(item)

	logger.info("[deduplicator] %s merged -> %s valid records", len(merged), len(valid))
	return valid


def deduplicate_competitors(competitors: list[Competitor]) -> list[Competitor]:
	"""Merge duplicate competitor records across sources."""
	if not competitors:
		logger.warning("[deduplicator] Empty competitor list received")
		return []

	if not _HAS_RAPIDFUZZ:
		logger.warning("[deduplicator] rapidfuzz not installed, falling back to exact-name grouping")

	groups = _group_by_similarity(competitors)
	if len(groups) == 1 and len(competitors) > 1:
		logger.warning("[deduplicator] All records collapsed into one group; returning original list to avoid data loss")
		return competitors

	merged = [_merge_group(group) for group in groups]
	validated = _validate(merged)
	return sorted(validated, key=lambda c: (_completeness_score(c), c.relevance_score), reverse=True)

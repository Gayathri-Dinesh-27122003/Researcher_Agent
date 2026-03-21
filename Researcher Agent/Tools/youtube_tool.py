# Tool layer - no LLM logic, only YouTube Data API calls and parsing
# Goal: find competitor channels, video popularity, and real client comments
# Returns list[Review] so youtube_agent.py can interpret the data

from __future__ import annotations

from typing import Any

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from Config.config import MAX_RESULTS_PER_SOURCE, YOUTUBE_API_KEY
from Utils.data_models import Review
from Utils.logger import get_logger


logger = get_logger("youtube_tool")

MINIMUM_VIEWS = 1000

youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY) if YOUTUBE_API_KEY else None


def _build_queries(query: str, city: str) -> list[str]:
	"""Generate generic business-focused search variations."""
	base = query.strip() or "local business"
	queries = [
		f"{base} {city}",
		f"best {base} in {city}",
		f"{base} customer review {city}",
	]

	return queries


def _safe_int(value: Any) -> int:
	try:
		return int(value)
	except (TypeError, ValueError):
		return 0


def _is_quota_error(exc: HttpError) -> bool:
	body = ""
	try:
		body = exc.content.decode("utf-8", errors="ignore")
	except Exception:
		body = str(exc)
	lowered = body.lower()
	return "quotaexceeded" in lowered or "quota exceeded" in lowered


def _query_keywords(query: str) -> list[str]:
	parts = [segment.strip().lower() for segment in query.replace("/", " ").replace("-", " ").split()]
	return [part for part in parts if len(part) > 2]


def _is_relevant(video: dict[str, Any], city: str, query: str) -> bool:
	snippet = video.get("snippet", {})
	stats = video.get("statistics", {})

	title = str(snippet.get("title", ""))
	description = str(snippet.get("description", ""))
	combined = f"{title} {description}".lower()

	if "sponsored" in combined or "paid promotion" in combined:
		return False

	views = _safe_int(stats.get("viewCount"))
	if views < MINIMUM_VIEWS:
		return False

	has_keyword = any(keyword in combined for keyword in _query_keywords(query))
	if not has_keyword:
		return False

	if city and city.lower() not in combined:
		return False

	return True


def _get_channel_info(channel_id: str) -> dict[str, Any]:
	"""Fetch channel audience and activity stats for competitor assessment."""
	if not youtube:
		return {}

	try:
		response = (
			youtube.channels()
			.list(part="snippet,statistics", id=channel_id, maxResults=1)
			.execute()
		)
		items = response.get("items", [])
		if not items:
			return {}

		item = items[0]
		snippet = item.get("snippet", {})
		stats = item.get("statistics", {})
		return {
			"subscriberCount": _safe_int(stats.get("subscriberCount")),
			"videoCount": _safe_int(stats.get("videoCount")),
			"customUrl": snippet.get("customUrl"),
		}
	except HttpError as exc:
		if _is_quota_error(exc):
			logger.warning("YouTube quota exceeded while fetching channel info.")
		else:
			logger.warning("Skipping channel %s due to API error: %s", channel_id, exc)
		return {}
	except Exception as exc:
		logger.warning("Skipping channel %s due to unexpected error: %s", channel_id, exc)
		return {}


def _extract_comments(video_id: str) -> list[dict[str, Any]]:
	"""Extract top 10 most relevant top-level comments for a video."""
	if not youtube:
		return []

	comments: list[dict[str, Any]] = []
	try:
		response = (
			youtube.commentThreads()
			.list(
				part="snippet",
				videoId=video_id,
				order="relevance",
				textFormat="plainText",
				maxResults=10,
			)
			.execute()
		)
		for item in response.get("items", []):
			snippet = (
				item.get("snippet", {})
				.get("topLevelComment", {})
				.get("snippet", {})
			)
			text = str(snippet.get("textDisplay", "")).strip()
			if not text:
				continue

			comments.append(
				{
					"text": text,
					"likeCount": _safe_int(snippet.get("likeCount")),
					"author": snippet.get("authorDisplayName"),
				}
			)
	except HttpError as exc:
		if _is_quota_error(exc):
			logger.warning("YouTube quota exceeded while fetching comments for %s.", video_id)
		else:
			logger.warning("Comments unavailable for video %s (disabled/private): %s", video_id, exc)
	except Exception as exc:
		logger.warning("Unexpected comment fetch error for video %s: %s", video_id, exc)

	return comments


def _search_videos(query: str, city: str, max_results: int) -> list[dict[str, Any]]:
	"""Search videos, enrich with statistics, and keep only relevant items."""
	if not youtube:
		return []

	search_limit = max(1, min(max_results, MAX_RESULTS_PER_SOURCE))
	videos: list[dict[str, Any]] = []
	seen_video_ids: set[str] = set()

	for q in _build_queries(query=query, city=city):
		try:
			response = (
				youtube.search()
				.list(
					part="snippet",
					q=q,
					type="video",
					maxResults=search_limit,
					regionCode="IN",
					relevanceLanguage="en",
				)
				.execute()
			)
		except HttpError as exc:
			if _is_quota_error(exc):
				logger.warning("YouTube quota exceeded during search; returning partial results.")
				return videos
			logger.warning("Search failed for query '%s': %s", q, exc)
			continue
		except Exception as exc:
			logger.warning("Unexpected YouTube search error for query '%s': %s", q, exc)
			continue

		video_ids: list[str] = []
		search_items = response.get("items", [])
		for item in search_items:
			video_id = item.get("id", {}).get("videoId")
			if not video_id or video_id in seen_video_ids:
				continue
			video_ids.append(video_id)

		if not video_ids:
			continue

		try:
			details = (
				youtube.videos()
				.list(part="snippet,statistics", id=",".join(video_ids), maxResults=search_limit)
				.execute()
			)
		except HttpError as exc:
			if _is_quota_error(exc):
				logger.warning("YouTube quota exceeded while fetching video details.")
				return videos
			logger.warning("Video detail lookup failed for query '%s': %s", q, exc)
			continue
		except Exception as exc:
			logger.warning("Unexpected video detail error for query '%s': %s", q, exc)
			continue

		for video in details.get("items", []):
			video_id = video.get("id")
			if not video_id or video_id in seen_video_ids:
				continue
			if not _is_relevant(video, city, query):
				continue

			videos.append(video)
			seen_video_ids.add(video_id)

			if len(videos) >= search_limit:
				return videos

	return videos


def search_youtube(query: str, city: str, max_results: int) -> list[Review]:
	"""Primary YouTube tool entrypoint used by youtube_agent.py."""
	if not YOUTUBE_API_KEY:
		logger.warning("YOUTUBE_API_KEY is missing. Returning empty results.")
		return []
	if not youtube:
		logger.warning("YouTube client could not initialize. Returning empty results.")
		return []

	videos = _search_videos(query=query, city=city, max_results=max_results)
	reviews: list[Review] = []

	for video in videos:
		video_id = video.get("id")
		snippet = video.get("snippet", {})
		stats = video.get("statistics", {})
		channel_id = snippet.get("channelId")
		channel_title = snippet.get("channelTitle") or "Unknown"

		channel_info = _get_channel_info(channel_id) if channel_id else {}
		video_url = f"https://youtube.com/watch?v={video_id}"

		description = str(snippet.get("description", ""))[:300]
		video_text = (
			f"[Video] {snippet.get('title', '')}\n"
			f"channel={channel_title} | published={snippet.get('publishedAt', '')}\n"
			f"views={_safe_int(stats.get('viewCount'))} | likes={_safe_int(stats.get('likeCount'))}\n"
			f"subscribers={channel_info.get('subscriberCount', 0)} | "
			f"channel_videos={channel_info.get('videoCount', 0)} | "
			f"handle={channel_info.get('customUrl', '')}\n"
			f"description={description}"
		)

		reviews.append(
			Review(
				planner_name=channel_title,
				reviewer=channel_title,
				text=video_text,
				platform="YouTube",
				date=snippet.get("publishedAt"),
				source="youtube",
				source_url=video_url,
			)
		)

		for comment in _extract_comments(video_id):
			comment_text = (
				f"[Comment] {comment.get('text', '')}\n"
				f"likes={comment.get('likeCount', 0)} | video={video_url}"
			)
			reviews.append(
				Review(
					planner_name=channel_title,
					reviewer=comment.get("author"),
					text=comment_text,
					platform="YouTube",
					date=snippet.get("publishedAt"),
					source="youtube",
					source_url=video_url,
				)
			)

	logger.info("Collected %s YouTube review rows for city='%s'.", len(reviews), city)
	return reviews

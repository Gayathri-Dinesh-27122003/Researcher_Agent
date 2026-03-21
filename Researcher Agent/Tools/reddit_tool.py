# Tool layer - no LLM logic, only PRAW calls and parsing
# Target: real customer opinions and competitor mentions from relevant communities
# Returns list[Review] for reddit_agent.py to interpret

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import praw
from prawcore.exceptions import Forbidden, NotFound, Redirect, ResponseException

from Config.config import (
	REDDIT_CLIENT_ID,
	REDDIT_CLIENT_SECRET,
	REDDIT_USER_AGENT,
)
from Utils.data_models import Review
from Utils.logger import get_logger


logger = get_logger("reddit_tool")

OFF_TOPIC_KEYWORDS = [
	"meme",
	"memes",
	"politics",
	"political",
	"election",
]


reddit = praw.Reddit(
	client_id=REDDIT_CLIENT_ID,
	client_secret=REDDIT_CLIENT_SECRET,
	user_agent=REDDIT_USER_AGENT,
)


def _query_keywords(query: str) -> list[str]:
	parts = [segment.strip().lower() for segment in query.replace("/", " ").replace("-", " ").split()]
	return [part for part in parts if len(part) > 2]


def _is_relevant(text: str, city: str, query: str) -> bool:
	"""Keep only content tied to the target city and query intent."""
	if not text:
		return False

	lowered = text.lower()
	has_keyword = any(keyword in lowered for keyword in _query_keywords(query))
	if not has_keyword:
		return False

	if city and city.lower() not in lowered:
		return False

	if any(off_topic in lowered for off_topic in OFF_TOPIC_KEYWORDS):
		return False

	return True


def _search_subreddits(
	query: str,
	city: str,
	subreddits: list[str],
	max_results: int,
	time_filter: str = "all",
) -> list[Any]:
	"""Search target subreddits and all-Reddit, skipping inaccessible communities."""
	posts: list[Any] = []
	seen_post_ids: set[str] = set()

	for subreddit_name in subreddits:
		try:
			subreddit = reddit.subreddit(subreddit_name)
			for post in subreddit.search(query, sort="relevance", time_filter=time_filter, limit=max_results):
				if post.id in seen_post_ids:
					continue
				if post.score < 2:
					continue

				text_blob = f"{post.title}\n{post.selftext or ''}"
				if not _is_relevant(text_blob, city, query):
					continue

				posts.append(post)
				seen_post_ids.add(post.id)
		except (Forbidden, NotFound, Redirect) as exc:
			logger.warning("Skipping subreddit %s: %s", subreddit_name, exc)
		except ResponseException as exc:
			logger.warning("Reddit response issue in %s: %s", subreddit_name, exc)
		except Exception as exc:
			logger.warning("Unexpected subreddit error for %s: %s", subreddit_name, exc)

		# Reddit API has practical request limits; throttle between subreddit searches.
		time.sleep(1)

	broad_query = f"{query} {city}".strip()
	try:
		all_subreddit = reddit.subreddit("all")
		for post in all_subreddit.search(broad_query, sort="relevance", time_filter=time_filter, limit=max_results):
			if post.id in seen_post_ids:
				continue
			if post.score < 2:
				continue

			text_blob = f"{post.title}\n{post.selftext or ''}"
			if not _is_relevant(text_blob, city, query):
				continue

			posts.append(post)
			seen_post_ids.add(post.id)
	except ResponseException as exc:
		logger.warning("Rate limit or Reddit API issue during broad search: %s", exc)
	except Exception as exc:
		logger.warning("Unexpected error during broad Reddit search: %s", exc)

	return posts


def _extract_comments(post: Any) -> list[Any]:
	"""Extract up to top 5 non-deleted comments for one post."""
	comments: list[Any] = []

	try:
		post.comment_sort = "top"
		post.comments.replace_more(limit=0)
		for comment in post.comments[:5]:
			body = (comment.body or "").strip()
			if not body or body in {"[deleted]", "[removed]"}:
				continue
			comments.append(comment)
	except Exception as exc:
		logger.warning("Comments unavailable for post %s: %s", getattr(post, "id", "?"), exc)

	return comments


def _parse_results(posts: list[Any], city: str, query: str) -> list[Review]:
	"""Convert raw posts/comments into Review models without LLM extraction."""
	reviews: list[Review] = []

	for post in posts:
		created = datetime.utcfromtimestamp(post.created_utc).strftime("%Y-%m-%d")
		subreddit_name = str(post.subreddit)
		author_name = str(post.author) if post.author else None

		post_text = (
			f"[Post] {post.title}\n"
			f"{(post.selftext or '').strip()}\n"
			f"score={post.score} | subreddit={subreddit_name} | url={post.url}"
		)

		reviews.append(
			Review(
				planner_name="Unknown",
				reviewer=author_name,
				text=post_text,
				platform="Reddit",
				date=created,
			)
		)

		for comment in _extract_comments(post):
			body = (comment.body or "").strip()
			if not _is_relevant(body, city, query):
				continue

			commenter = str(comment.author) if comment.author else None
			comment_text = f"[Comment] {body}\nscore={comment.score} | from={subreddit_name}"

			reviews.append(
				Review(
					planner_name="Unknown",
					reviewer=commenter,
					text=comment_text,
					platform="Reddit",
					date=created,
				)
			)

	return reviews


def search_reddit(
	query: str,
	city: str,
	subreddits: list[str],
	max_results: int,
	time_filter: str = "all",
) -> list[Review]:
	"""Primary Reddit entrypoint used by reddit_agent.py."""
	if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
		logger.warning("Reddit credentials missing; returning empty results.")
		return []
	if not subreddits:
		logger.warning("No subreddits were provided; returning empty results.")
		return []

	posts = _search_subreddits(
		query=query,
		city=city,
		subreddits=subreddits,
		max_results=max_results,
		time_filter=time_filter,
	)
	return _parse_results(posts=posts, city=city, query=query)

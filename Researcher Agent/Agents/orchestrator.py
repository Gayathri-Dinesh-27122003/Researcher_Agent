from __future__ import annotations

from Utils.data_models import ResearchContext, ResearchInput, ResearchTask
from Utils.logger import get_logger


logger = get_logger("orchestrator")


def _build_query(business_type: str, city: str) -> str:
	base = business_type.strip()
	return f"{base} in {city}".strip()


def _search_queries_for_business(business_type: str, city: str) -> list[str]:
	b = business_type.strip()
	return [
		f"best {b} {city}",
		f"top rated {b} {city}",
		f"{b} pricing {city}",
		f"{b} reviews {city}",
	]


def _subreddits_for_business(business_type: str) -> list[str]:
	b = business_type.lower()
	if any(token in b for token in ["restaurant", "cafe", "food"]):
		return ["india", "AskIndia", "IndianFood", "cityguides"]
	if any(token in b for token in ["doctor", "clinic", "hospital", "dentist"]):
		return ["india", "AskIndia", "TwoXIndia", "Health"]
	if any(token in b for token in ["gym", "fitness", "trainer"]):
		return ["india", "AskIndia", "Fitness", "IndianFitness"]
	return ["india", "AskIndia", "smallbusiness", "entrepreneur"]


def _directory_platform_for_business(business_type: str) -> str:
	b = business_type.lower()
	if any(token in b for token in ["restaurant", "cafe", "food"]):
		return "zomato"
	if any(token in b for token in ["doctor", "clinic", "hospital", "dentist"]):
		return "practo"
	if any(token in b for token in ["gym", "fitness", "trainer"]):
		return "sulekha"
	return "justdial"


def run(research_input: ResearchInput, max_results: int = 10) -> tuple[list[ResearchTask], ResearchContext]:
	"""Generate research tasks and context for downstream parallel agent execution."""
	query = _build_query(research_input.business_type, research_input.city)
	queries = _search_queries_for_business(research_input.business_type, research_input.city)
	subreddits = _subreddits_for_business(research_input.business_type)
	platform = _directory_platform_for_business(research_input.business_type)

	context = ResearchContext(
		business_type=research_input.business_type,
		city=research_input.city,
		search_queries=queries,
		subreddits=subreddits,
		directory_platform=platform,
		pricing_terms=["price", "cost", "package", "rate", "fee"],
		pain_points=["delay", "service quality", "hidden charges", "poor communication"],
	)

	tasks: list[ResearchTask] = []
	task_id = 1
	for q in queries:
		tasks.append(
			ResearchTask(
				task_id=f"g{task_id}",
				agent="google",
				query=q,
				city=research_input.city,
				max_results=max_results,
			)
		)
		task_id += 1

	tasks.append(
		ResearchTask(
			task_id="r1",
			agent="reddit",
			query=query,
			city=research_input.city,
			subreddits=subreddits,
			max_results=max_results,
		)
	)
	tasks.append(
		ResearchTask(
			task_id="y1",
			agent="youtube",
			query=query,
			city=research_input.city,
			max_results=max_results,
		)
	)
	tasks.append(
		ResearchTask(
			task_id="d1",
			agent="directory",
			query=research_input.business_type,
			city=research_input.city,
			platform=platform,
			max_results=max_results,
		)
	)

	logger.info(
		"Planned %s tasks | business_type=%s | city=%s | platform=%s",
		len(tasks),
		research_input.business_type,
		research_input.city,
		platform,
	)
	return tasks, context


def run_research(research_input: ResearchInput, max_results: int = 10) -> tuple[list[ResearchTask], ResearchContext]:
	"""Backward-compatible alias for callers using the previous function name."""
	return run(research_input=research_input, max_results=max_results)

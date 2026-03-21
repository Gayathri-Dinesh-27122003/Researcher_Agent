from __future__ import annotations

from Tools.youtube_tool import search_youtube
from Utils.data_models import AgentResult, ResearchContext, ResearchTask, Review
from Utils.logger import get_logger, log_agent_result


logger = get_logger("youtube_agent")


def run(task: ResearchTask, context: ResearchContext) -> AgentResult:
	reviews = search_youtube(query=task.query, city=context.city, max_results=task.max_results)
	status = "success" if reviews else "no_results"
	result = AgentResult(
		task_id=task.task_id,
		agent=task.agent,
		status=status,
		reviews=reviews,
		error_message=None if reviews else "youtube tool returned no results",
	)
	log_agent_result(logger, result)
	logger.info(
		"[youtube_agent] task=%s | query=\"%s\" | found=%s | status=%s",
		task.task_id,
		task.query,
		len(reviews),
		result.status,
	)
	return result


def run_youtube_agent(query: str, city: str, max_results: int) -> list[Review]:
	"""Backward-compatible wrapper for older orchestrator flow."""
	task = ResearchTask(task_id="youtube_legacy", agent="youtube", query=query, city=city, max_results=max_results)
	context = ResearchContext(business_type=query, city=city)
	result = run(task=task, context=context)
	return result.reviews

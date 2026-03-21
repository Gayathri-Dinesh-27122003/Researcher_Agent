from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.util import find_spec
from pathlib import Path

from Agents import analyst_agent, directory_agent, google_agent, orchestrator, reddit_agent, report_writer, youtube_agent
from Config.config import MAX_REFLECTION_ROUNDS, validate_config
from Utils.data_models import AgentResult, AnalystOutput, ResearchContext, ResearchInput, ResearchTask
from Utils.logger import get_logger


# Entry point - wires all agents together
# Usage: python main.py --business "cloud kitchen" --city "Pune"
# Agents run in parallel via ThreadPoolExecutor
# Analyst loop runs up to MAX_REFLECTION_ROUNDS before forcing report

logger = get_logger("main")


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Market Research Agent")
	parser.add_argument("--business", required=True, help="Type of business to research")
	parser.add_argument("--city", required=True, help="City to research in")
	parser.add_argument("--max-results", type=int, default=10, help="Maximum records per task")
	return parser.parse_args()


def preflight_checks() -> None:
	validate_config()
	Path("output").mkdir(exist_ok=True)

	if find_spec("praw") is None:
		logger.warning("[main] praw not installed - Reddit agent may fail")
	if find_spec("googleapiclient") is None:
		logger.warning("[main] google-api-python-client not installed - YouTube agent may fail")

	logger.info("[main] Preflight checks passed")


def _agent_summary(result: AgentResult) -> str:
	if result.agent == "google":
		return f"{len(result.data)} competitors found"
	if result.agent == "directory":
		return f"{len(result.data)} listings found"
	if result.agent == "reddit":
		return f"{len(result.reviews)} reviews found"
	if result.agent == "youtube":
		return f"{len(result.reviews)} channels/reviews found"
	return f"{result.result_count} records found"


def run_agents_parallel(tasks: list[ResearchTask], context: ResearchContext) -> list[AgentResult]:
	agent_map = {
		"google": google_agent,
		"reddit": reddit_agent,
		"youtube": youtube_agent,
		"directory": directory_agent,
	}

	results: list[AgentResult] = []
	valid_tasks = [task for task in tasks if task.agent in agent_map]

	with ThreadPoolExecutor(max_workers=4) as executor:
		futures = {
			executor.submit(agent_map[task.agent].run, task, context): task
			for task in valid_tasks
		}

		for future in as_completed(futures):
			task = futures[future]
			try:
				result = future.result()
				results.append(result)
				logger.info("[main] %s agent completed | task=%s", task.agent, task.task_id)
				print(f"  {task.agent:<14} done  |  {_agent_summary(result)}")
			except Exception as exc:
				logger.error("[main] %s agent failed | task=%s | error=%s", task.agent, task.task_id, exc)

	return results


def run_analyst_loop(agent_results: list[AgentResult], context: ResearchContext) -> AnalystOutput:
	reflection_round = 0
	latest_output: AnalystOutput | None = None

	while reflection_round < MAX_REFLECTION_ROUNDS:
		print(f"\nAnalyst reviewing data... (round {reflection_round + 1})")
		logger.info("[main] Analyst round %s", reflection_round + 1)

		analyst_output = analyst_agent.run(agent_results, context)
		latest_output = analyst_output

		if analyst_output.status == "ready":
			logger.info("[main] Analyst satisfied | confidence=%s/10", analyst_output.confidence_score)
			print(f"  confidence: {analyst_output.confidence_score}/10 - proceeding to report")
			return analyst_output

		if analyst_output.status == "needs_more_data":
			logger.info("[main] Analyst requesting more data | gaps=%s", len(analyst_output.gap_tasks))
			print(f"  analyst requested more data | gap tasks: {len(analyst_output.gap_tasks)}")
			gap_results = run_agents_parallel(analyst_output.gap_tasks, context)
			agent_results.extend(gap_results)
			reflection_round += 1
			continue

		if analyst_output.status == "insufficient_data":
			logger.warning("[main] Insufficient data to complete research")
			return analyst_output

		reflection_round += 1

	logger.warning("[main] Hit reflection cap (%s rounds), proceeding with current data", MAX_REFLECTION_ROUNDS)
	return latest_output or AnalystOutput(status="insufficient_data", missing_data=["Analyst produced no output"])  # type: ignore[call-arg]


def run_research(business_type: str, city: str, max_results: int = 10) -> str:
	validate_config()
	research_input = ResearchInput(business_type=business_type, city=city)
	tasks, context = orchestrator.run(research_input, max_results=max_results)

	print("\nStarting market research...")
	print(f"  business : {business_type}")
	print(f"  city     : {city}\n")

	agent_types = sorted({task.agent for task in tasks})
	print(f"Orchestrator generated {len(tasks)} tasks across {len(agent_types)} agents\n")

	print("Running research agents...")
	agent_results = run_agents_parallel(tasks, context)

	analyst_output = run_analyst_loop(agent_results, context)

	print("\nWriting report...")
	report_path = report_writer.run(analyst_output, context)
	print(f"  Report saved to: {report_path}")

	return report_path


if __name__ == "__main__":
	args = _parse_args()
	logger.info("[main] Starting research | business=%s | city=%s", args.business, args.city)

	preflight_checks()

	try:
		report_path = run_research(args.business, args.city, max_results=args.max_results)
		print(f"\nReport saved to: {report_path}\n")
	except KeyboardInterrupt:
		logger.info("[main] Research interrupted by user")
	except Exception as exc:
		logger.error("[main] Unexpected error: %s", exc, exc_info=True)
		print("\nResearch failed. Check output/run.log for details.\n")

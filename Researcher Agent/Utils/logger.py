# Shared logger — every agent and tool calls get_logger(__name__)

import logging
from pathlib import Path

from Utils.data_models import AgentResult


_LOGGER_CONFIGURED = False


def _configure_logging() -> None:
	global _LOGGER_CONFIGURED
	if _LOGGER_CONFIGURED:
		return

	formatter = logging.Formatter(
		fmt="%(asctime)s | %(name)s | %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)

	root_logger = logging.getLogger()
	root_logger.setLevel(logging.INFO)

	# Avoid duplicated lines if this module is imported multiple times.
	for handler in list(root_logger.handlers):
		root_logger.removeHandler(handler)

	console_handler = logging.StreamHandler()
	console_handler.setLevel(logging.INFO)
	console_handler.setFormatter(formatter)
	root_logger.addHandler(console_handler)

	try:
		log_dir = Path("output")
		log_dir.mkdir(parents=True, exist_ok=True)
		file_handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
		file_handler.setLevel(logging.INFO)
		file_handler.setFormatter(formatter)
		root_logger.addHandler(file_handler)
	except Exception as exc:
		root_logger.warning("File logging disabled: %s", exc)

	_LOGGER_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
	"""Return a logger tagged with the caller's module or agent name."""
	_configure_logging()
	return logging.getLogger(name)


def log_agent_result(logger: logging.Logger, result: AgentResult) -> None:
	"""Log a standardized one-line summary for any agent result."""
	message = (
		f"task_id={result.task_id} | status={result.status} | "
		f"result_count={result.result_count}"
	)
	if result.error_message:
		message = f"{message} | error={result.error_message}"

	logger.info(message)

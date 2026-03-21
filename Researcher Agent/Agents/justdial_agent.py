from __future__ import annotations

from Tools.directory_tool import search_directory
from Utils.data_models import Competitor


def run_directory_agent(query: str, city: str, platform: str, max_results: int) -> list[Competitor]:
	"""Fetch structured directory listings from a selected platform."""
	return search_directory(query=query, city=city, platform=platform, max_results=max_results)

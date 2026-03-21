from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from Config.config import OPENAI_API_KEY
from Utils.data_models import AnalystOutput, ResearchContext
from Utils.logger import get_logger


# Report writer - final agent in pipeline
# Input: AnalystOutput from analyst_agent
# Output: single markdown report saved to output/
# Rule: every section must reference specific data, no generic statements
# Rule: if data is missing say so clearly, never fabricate confidence

logger = get_logger("report_writer")


def _add_confidence_banner(confidence_score: float, missing_data: list[str]) -> str:
	if confidence_score >= 6:
		return ""

	missing = "\n".join([f"> - {item}" for item in (missing_data or ["No additional details provided"])])
	return (
		f"> WARNING: Research Confidence: {confidence_score}/10\n"
		"> This report is based on limited data. Treat findings as directional\n"
		"> rather than definitive. The following data was unavailable:\n"
		f"{missing}\n\n"
	)


def _format_currency(value: float | None) -> str:
	if value is None:
		return "N/A"
	return f"INR {value:,.0f}".replace(",", ",")


def _generate_section(section_name: str, data: dict, context: ResearchContext) -> str:
	if not OPENAI_API_KEY:
		return ""

	client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0.2)
	system_prompt = (
		"You are a business consultant writing a concise market research report section in markdown. "
		"Reference only provided data. If data is missing, say that clearly."
	)
	human_prompt = (
		f"Section: {section_name}\n"
		f"Business type: {context.business_type}\n"
		f"City: {context.city}\n"
		f"Data: {json.dumps(data, ensure_ascii=False)}\n\n"
		"Formatting requirements:\n"
		"- Executive Summary: maximum 3 sentences.\n"
		"- Top Competitors: use markdown headings and bullets.\n"
		"- Pricing Analysis: include clear tier-level interpretation.\n"
		"- Recommendations: numbered list with one-line rationale each.\n"
		"- No generic filler.\n"
	)

	response = client.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
	return (response.content or "").strip()


def _raw_contact_table(analyst_output: AnalystOutput) -> str:
	headers = "| Name | City | Phone | Website | Rating | Source |"
	divider = "|------|------|-------|---------|--------|--------|"
	rows = [headers, divider]

	for item in analyst_output.top_competitors:
		rating = f"{item.rating:.1f}" if item.rating is not None else "N/A"
		rows.append(
			"| {name} | {city} | {phone} | {website} | {rating} | {source} |".format(
				name=item.name or "N/A",
				city=item.city or "N/A",
				phone=item.phone or "N/A",
				website=item.website or "N/A",
				rating=rating,
				source=item.source or "N/A",
			)
		)

	return "\n".join(rows)


def _build_sections(analyst_output: AnalystOutput, context: ResearchContext) -> tuple[list[str], list[str]]:
	section_errors: list[str] = []
	sections: list[str] = []
	now = datetime.now().strftime("%Y-%m-%d")
	directory_platform = context.directory_platform or "directory"

	header = (
		f"# Market Research Report: {context.business_type} in {context.city}\n"
		f"Generated on: {now}\n"
		f"Research confidence: {analyst_output.confidence_score}/10\n"
		f"Sources: Google, Reddit, YouTube, {directory_platform}\n"
		f"Total competitors analysed: {analyst_output.competitor_count}\n\n"
	)
	sections.append(header)

	banner = _add_confidence_banner(analyst_output.confidence_score, analyst_output.missing_data)
	if banner:
		sections.append(banner)

	if analyst_output.status == "insufficient_data":
		minimal = [
			"## Executive Summary",
			"Research could not be completed with sufficient data across sources.",
			"",
			"## Data Limitations",
			"- Insufficient source data was available to generate full analysis.",
		]
		if analyst_output.missing_data:
			minimal.extend([f"- {item}" for item in analyst_output.missing_data])
		minimal.extend(["", "## Raw Competitor Contact List", _raw_contact_table(analyst_output)])
		sections.append("\n".join(minimal))
		return sections, section_errors

	section_specs = [
		("Executive Summary", {"confidence_score": analyst_output.confidence_score, "market_gaps": analyst_output.market_gaps}),
		("Competitive Landscape", {"top_competitors": [c.model_dump() for c in analyst_output.top_competitors]}),
		("Top Competitors", {"top_competitors": [c.model_dump() for c in analyst_output.top_competitors]}),
		("Pricing Analysis", {"pricing_tiers": analyst_output.pricing_tiers}),
		("Market Gaps and Opportunities", {"market_gaps": analyst_output.market_gaps}),
		("Customer Sentiment", {"customer_sentiment": analyst_output.customer_sentiment}),
		("Why Customers Switch", {"switching_reasons": analyst_output.switching_reasons}),
		("Recommendations for a New Entrant", {"market_gaps": analyst_output.market_gaps, "pricing_tiers": analyst_output.pricing_tiers}),
	]

	for section_name, payload in section_specs:
		try:
			body = _generate_section(section_name=section_name, data=payload, context=context)
			if not body:
				raise ValueError("empty section content")
			sections.append(f"## {section_name}\n{body}\n")
		except Exception as exc:
			section_errors.append(f"{section_name}: {exc}")

	limitations_lines = ["## Data Limitations"]
	if analyst_output.confidence_score < 6:
		limitations_lines.append(
			f"Confidence is low ({analyst_output.confidence_score}/10). Findings should be treated as directional."
		)
	if analyst_output.missing_data:
		limitations_lines.extend([f"- {item}" for item in analyst_output.missing_data])
	if section_errors:
		limitations_lines.append("- Some sections could not be generated and were skipped:")
		limitations_lines.extend([f"  - {item}" for item in section_errors])
	if not analyst_output.missing_data and not section_errors:
		limitations_lines.append("No major data limitations were reported by the analyst.")
	sections.append("\n".join(limitations_lines) + "\n")

	sections.append("## Raw Competitor Contact List\n" + _raw_contact_table(analyst_output) + "\n")
	return sections, section_errors


def _assemble(sections: list[str]) -> str:
	return "\n".join(section.strip() for section in sections if section).strip() + "\n"


def _save(markdown: str, context: ResearchContext) -> str:
	Path("output").mkdir(exist_ok=True)
	today = datetime.now().strftime("%Y%m%d")
	filename = f"output/report_{context.business_type}_{context.city}_{today}.md"
	filename = filename.replace(" ", "_").lower()

	with open(filename, "w", encoding="utf-8") as handle:
		handle.write(markdown)

	logger.info("[report_writer] Report saved to %s", filename)
	return filename


def run(analyst_output: AnalystOutput, context: ResearchContext) -> str:
	Path("output").mkdir(exist_ok=True)
	sections, _errors = _build_sections(analyst_output=analyst_output, context=context)
	markdown = _assemble(sections)
	report_path = _save(markdown, context)
	return report_path

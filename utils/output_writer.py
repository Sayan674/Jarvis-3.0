"""
utils/output_writer.py
----------------------
Write all generated study materials to structured text files in the
outputs/ directory.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

from config import OUTPUT_DIR

logger = logging.getLogger(__name__)


class OutputWriter:
    """
    Serialises and saves study materials to disk.

    Parameters
    ----------
    output_dir : str  – directory for all output files.
    """

    def __init__(self, output_dir: str = OUTPUT_DIR) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _timestamped_path(self, filename: str) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"{ts}_{filename}"

    def write_summary(self, summary: str, doc_name: str) -> Path:
        path = self._timestamped_path(f"summary_{doc_name}.txt")
        path.write_text(f"SUMMARY – {doc_name}\n{'='*60}\n\n{summary}\n", encoding="utf-8")
        logger.info("Summary written: %s", path)
        return path

    def write_flashcards(self, flashcards: list[dict], doc_name: str) -> Path:
        path = self._timestamped_path(f"flashcards_{doc_name}.txt")
        lines = [f"FLASHCARDS – {doc_name}\n{'='*60}\n"]
        for i, fc in enumerate(flashcards, 1):
            lines.append(f"\n[Card {i}]")
            lines.append(f"  FRONT: {fc['front']}")
            lines.append(f"  BACK : {fc['back']}")
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Flashcards written: %s", path)
        return path

    def write_mcqs(self, mcqs: list[dict], doc_name: str) -> Path:
        path = self._timestamped_path(f"mcqs_{doc_name}.txt")
        lines = [f"MCQs – {doc_name}\n{'='*60}\n"]
        for i, q in enumerate(mcqs, 1):
            lines.append(f"\nQ{i}. {q['question']}")
            for label, opt in q["options"].items():
                lines.append(f"    {label}) {opt}")
            lines.append(f"  ✓ Answer: {q['answer']}")
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("MCQs written: %s", path)
        return path

    def write_viva(self, questions: list[dict], doc_name: str) -> Path:
        path = self._timestamped_path(f"viva_{doc_name}.txt")
        lines = [f"VIVA QUESTIONS – {doc_name}\n{'='*60}\n"]
        for i, q in enumerate(questions, 1):
            lines.append(f"\nQ{i}. [{q['category']}]  {q['question']}")
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Viva questions written: %s", path)
        return path

    def write_study_plan(self, plan_dict: dict, doc_name: str) -> Path:
        path = self._timestamped_path(f"study_plan_{doc_name}.txt")
        lines = [
            f"PERSONALISED STUDY PLAN – {doc_name}",
            "=" * 60,
            f"Subject    : {plan_dict['subject']}",
            f"Difficulty : {plan_dict['difficulty']}",
            f"Concepts   : {plan_dict['total_concepts']}",
            f"Total Days : {plan_dict['total_days']}",
            f"Total Hours: {plan_dict['total_hours']} hrs",
            "\nRecommended Study Techniques:",
        ]
        for tip in plan_dict["recommended_tips"]:
            lines.append(f"  • {tip}")

        lines.append("\nDay-by-Day Schedule:")
        for day in plan_dict["days"]:
            lines.append(f"\n  Day {day['day_number']}  ({day['total_minutes']} min)")
            for s in day["sessions"]:
                lines.append(
                    f"    [{s['duration_min']} min] {s['topic']}\n"
                    f"            → {s['technique']}"
                )

        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Study plan written: %s", path)
        return path

    def write_report(self, data: dict, doc_name: str) -> Path:
        """Write a full JSON report containing all outputs."""
        path = self._timestamped_path(f"full_report_{doc_name}.json")
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Full report written: %s", path)
        return path

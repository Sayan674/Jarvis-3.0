"""
planner/study_planner.py
------------------------
Personalised study plan generator.

The plan is built from three signals:
  1. Document size   – number of words / sentences (proxy for reading load).
  2. Difficulty      – Easy / Medium / Hard (from DifficultyClassifier).
  3. Concepts        – list of key topics that need separate revision sessions.

Output
------
A StudyPlan dataclass with:
  - A day-by-day schedule (list of StudyDay objects).
  - An overall effort estimate (total hours).
  - Recommended revision techniques per difficulty level.
"""

import logging
import math
from dataclasses import dataclass, field

from config import DAILY_STUDY_HOURS

logger = logging.getLogger(__name__)


@dataclass
class StudySession:
    """A single study session within a day."""
    topic:        str
    duration_min: int
    technique:    str


@dataclass
class StudyDay:
    """All sessions scheduled for one study day."""
    day_number: int
    sessions:   list[StudySession] = field(default_factory=list)

    @property
    def total_minutes(self) -> int:
        return sum(s.duration_min for s in self.sessions)


@dataclass
class StudyPlan:
    """The complete personalised study plan."""
    subject:           str
    difficulty:        str
    total_concepts:    int
    total_days:        int
    total_hours:       float
    days:              list[StudyDay]
    recommended_tips:  list[str]


# ── Technique libraries ────────────────────────────────────────────────────────

_EASY_TECHNIQUES = [
    "Read the section once and highlight key points.",
    "Summarise each concept in one sentence.",
    "Create simple flashcards for definitions.",
]

_MEDIUM_TECHNIQUES = [
    "Use the Feynman Technique: explain the concept as if teaching a child.",
    "Draw concept maps linking related ideas.",
    "Solve 2–3 practice problems per concept.",
    "Write brief revision notes from memory (active recall).",
]

_HARD_TECHNIQUES = [
    "Spaced repetition: review concepts on days 1, 3, 7, and 14.",
    "Work through past exam questions for this topic.",
    "Form a study group and quiz each other on key concepts.",
    "Derive or re-derive key equations / proofs from scratch.",
    "Use the Cornell note-taking method for dense material.",
]

_TIPS: dict[str, list[str]] = {
    "Easy":   _EASY_TECHNIQUES,
    "Medium": _MEDIUM_TECHNIQUES,
    "Hard":   _HARD_TECHNIQUES,
}


class StudyPlanner:
    """
    Builds a personalised study schedule.

    Parameters
    ----------
    daily_hours : float  – hours the student can study per day.
    """

    # Minutes allocated per concept, indexed by difficulty
    _MINUTES_PER_CONCEPT: dict[str, int] = {
        "Easy":   20,
        "Medium": 35,
        "Hard":   55,
    }

    # Extra minutes for reading the full document
    _READING_MINUTES: dict[str, int] = {
        "Easy":   30,
        "Medium": 50,
        "Hard":   75,
    }

    def __init__(self, daily_hours: float = DAILY_STUDY_HOURS) -> None:
        self.daily_minutes = int(daily_hours * 60)

    def create_plan(
        self,
        subject: str,
        difficulty: str,
        concepts: list[str],
        word_count: int,
    ) -> StudyPlan:
        """
        Generate a day-by-day study plan.

        Parameters
        ----------
        subject    : str        – predicted subject label.
        difficulty : str        – predicted difficulty label.
        concepts   : list[str]  – extracted concepts.
        word_count : int        – document word count (affects reading time).

        Returns
        -------
        StudyPlan
        """
        difficulty = difficulty if difficulty in _TIPS else "Medium"

        minutes_per_concept = self._MINUTES_PER_CONCEPT[difficulty]
        reading_minutes     = self._READING_MINUTES[difficulty]

        # Scale reading time by document length
        reading_minutes = min(reading_minutes + word_count // 500 * 5, 120)

        # Build a flat list of (topic, duration_min, technique)
        sessions_raw: list[tuple[str, int, str]] = []

        # Day 1: always starts with a full read-through
        sessions_raw.append(
            ("Full document read-through", reading_minutes, "Highlight key sentences and definitions.")
        )

        techniques = _TIPS[difficulty]
        for idx, concept in enumerate(concepts):
            technique = techniques[idx % len(techniques)]
            sessions_raw.append((concept.title(), minutes_per_concept, technique))

        # Revision session at the end
        sessions_raw.append(
            ("Overall revision & self-testing", 30, "Answer all flashcards and viva questions.")
        )

        # Pack sessions into days
        days:    list[StudyDay] = []
        day_num  = 1
        current  = StudyDay(day_number=day_num)

        for topic, duration, technique in sessions_raw:
            session = StudySession(topic=topic, duration_min=duration, technique=technique)
            if current.total_minutes + duration > self.daily_minutes and current.sessions:
                days.append(current)
                day_num += 1
                current = StudyDay(day_number=day_num)
            current.sessions.append(session)

        if current.sessions:
            days.append(current)

        total_minutes = sum(s.duration_min for d in days for s in d.sessions)
        total_hours   = round(total_minutes / 60, 1)

        logger.info(
            "StudyPlan created | subject=%s  difficulty=%s  days=%d  hours=%.1f",
            subject, difficulty, len(days), total_hours,
        )

        return StudyPlan(
            subject=subject,
            difficulty=difficulty,
            total_concepts=len(concepts),
            total_days=len(days),
            total_hours=total_hours,
            days=days,
            recommended_tips=_TIPS[difficulty],
        )

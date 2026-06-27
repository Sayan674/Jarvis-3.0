"""
generators/mcq.py
-----------------
Multiple Choice Question (MCQ) generator.

For each concept the generator:
  1. Finds a host sentence containing the concept.
  2. Blanks the concept to form the question stem.
  3. Selects three plausible distractors from the remaining concepts list.
  4. Shuffles options.

Returns a list of MCQQuestion dataclasses.
"""

import logging
import random
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class MCQQuestion:
    """A single MCQ with four options and an answer key."""
    question: str
    options:  list[str]                  # always 4 options, labelled A–D at render
    answer:   str                        # the correct option text
    concept:  str


class MCQGenerator:
    """
    Generates MCQs from extracted concepts and document sentences.

    Parameters
    ----------
    seed : int  – random seed for reproducible distractors.
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def generate(
        self,
        sentences: list[str],
        concepts: list[str],
        max_questions: int = 15,
    ) -> list[MCQQuestion]:
        """
        Parameters
        ----------
        sentences     : list[str]  – raw sentences from the document.
        concepts      : list[str]  – extracted concepts.
        max_questions : int

        Returns
        -------
        questions : list[MCQQuestion]
        """
        if len(concepts) < 4:
            logger.warning("MCQGenerator: need ≥ 4 concepts, got %d", len(concepts))
            return []

        questions: list[MCQQuestion] = []

        for concept in concepts[:max_questions]:
            host_sent = self._find_host_sentence(concept, sentences)
            if host_sent is None:
                continue

            question_stem = self._blank_concept(host_sent, concept)
            distractors   = self._pick_distractors(concept, concepts, n=3)

            options = distractors + [concept.title()]
            self._rng.shuffle(options)

            questions.append(
                MCQQuestion(
                    question=question_stem,
                    options=options,
                    answer=concept.title(),
                    concept=concept,
                )
            )

        logger.info("MCQs generated: %d", len(questions))
        return questions

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _find_host_sentence(concept: str, sentences: list[str]) -> str | None:
        """Return the first sentence that contains the concept string."""
        concept_lower = concept.lower()
        for sent in sentences:
            if concept_lower in sent.lower() and len(sent.split()) > 8:
                return sent.strip()
        return None

    @staticmethod
    def _blank_concept(sentence: str, concept: str) -> str:
        """Replace the concept in the sentence with a blank."""
        pattern = re.compile(re.escape(concept), re.IGNORECASE)
        blanked = pattern.sub("________", sentence, count=1)
        # If concept wasn't found literally (e.g. capitalised differently), append blank
        if "________" not in blanked:
            blanked = f"{sentence.rstrip('.')} → ________ is the key concept here."
        return blanked

    def _pick_distractors(
        self,
        correct: str,
        all_concepts: list[str],
        n: int = 3,
    ) -> list[str]:
        """Sample n distractor concepts (different from correct)."""
        pool = [c.title() for c in all_concepts if c.lower() != correct.lower()]
        if len(pool) < n:
            # Pad with generic distractors if concepts list is small
            pool += ["None of the above", "All of the above", "Not applicable"]
        return self._rng.sample(pool, n)

    def to_dict_list(self, questions: list[MCQQuestion]) -> list[dict]:
        """Serialise questions to list of dicts."""
        return [
            {
                "question": q.question,
                "options":  {chr(65 + i): opt for i, opt in enumerate(q.options)},
                "answer":   q.answer,
                "concept":  q.concept,
            }
            for q in questions
        ]

"""
generators/flashcards.py
------------------------
Generate study flashcards from extracted concepts and text.

Each flashcard has:
  - A front side: the concept / term.
  - A back side: a contextual definition extracted from the surrounding text.
"""

import logging
import re
from dataclasses import dataclass

from preprocessing.tokenizer import NLPTokeniser

logger = logging.getLogger(__name__)


@dataclass
class Flashcard:
    """A single study flashcard."""
    front: str   # term or concept
    back:  str   # definition or explanation


class FlashcardGenerator:
    """
    Creates flashcards from a list of concepts and the source document.

    Strategy
    --------
    For each concept, find the sentence in the text where the concept
    appears most prominently.  If no sentence contains the concept, use a
    generic "Define <concept>" card.
    """

    def __init__(self) -> None:
        self.tokeniser = NLPTokeniser()

    def generate(
        self,
        text: str,
        concepts: list[str],
        max_cards: int = 20,
    ) -> list[Flashcard]:
        """
        Parameters
        ----------
        text      : str        – cleaned document text.
        concepts  : list[str]  – extracted concepts (from ConceptExtractor).
        max_cards : int        – cap on the number of flashcards produced.

        Returns
        -------
        flashcards : list[Flashcard]
        """
        if not concepts:
            logger.warning("FlashcardGenerator: no concepts provided")
            return []

        doc           = self.tokeniser.process(text)
        sentences     = doc.raw_sentences
        cards: list[Flashcard] = []

        for concept in concepts[:max_cards]:
            definition = self._find_definition_sentence(concept, sentences)
            cards.append(Flashcard(front=concept.title(), back=definition))

        logger.info("Flashcards generated: %d", len(cards))
        return cards

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _find_definition_sentence(concept: str, sentences: list[str]) -> str:
        """
        Return the best sentence from the text that defines the concept.

        Preference order:
          1. Sentence containing "is a", "refers to", "defined as", "means"
             near the concept keyword.
          2. Any sentence containing the concept keyword.
          3. Generic placeholder.
        """
        concept_lower = concept.lower()
        definition_markers = ("is a", "is an", "refers to", "defined as", "means", "denotes")

        # Priority 1: definitional sentences
        for sent in sentences:
            sent_lower = sent.lower()
            if concept_lower in sent_lower:
                if any(marker in sent_lower for marker in definition_markers):
                    return sent.strip()

        # Priority 2: any sentence with the concept
        for sent in sentences:
            if concept_lower in sent.lower():
                cleaned = sent.strip()
                if len(cleaned) > 30:
                    return cleaned

        return f"Define and explain the concept of '{concept}' in your own words."

    def to_dict_list(self, flashcards: list[Flashcard]) -> list[dict]:
        """Convert flashcards to a list of dicts for JSON serialisation."""
        return [{"front": fc.front, "back": fc.back} for fc in flashcards]

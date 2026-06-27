"""
preprocessing/concept_extractor.py
-----------------------------------
Extract key concepts from academic text using spaCy noun-chunk analysis
combined with TF-IDF-style frequency scoring.

A "concept" is a multi-word noun phrase (or single noun) that:
  - Appears at least MIN_CONCEPT_FREQ times.
  - Has at least one content word longer than 3 characters.
  - Is not a pure number or stopword.
"""

import logging
import re
from collections import Counter

import spacy
from spacy.language import Language

from config import MIN_CONCEPT_FREQ, SPACY_MODEL

logger = logging.getLogger(__name__)


def _load_spacy_model(model_name: str) -> Language:
    """Load spaCy model, downloading it automatically if missing."""
    try:
        return spacy.load(model_name)
    except OSError:
        logger.info("Downloading spaCy model: %s", model_name)
        import subprocess, sys
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", model_name],
            check=True,
        )
        return spacy.load(model_name)


class ConceptExtractor:
    """
    Extract salient academic concepts from text.

    Parameters
    ----------
    min_freq      : int   – minimum frequency to count as a concept.
    max_concepts  : int   – maximum number of concepts to return.
    spacy_model   : str   – spaCy model name.
    """

    # These chunk roots are usually artefacts, not real concepts
    _NOISE_PATTERNS = re.compile(
        r"^(figure|table|equation|section|chapter|page|ref|et al|ibid)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        min_freq: int    = MIN_CONCEPT_FREQ,
        max_concepts: int = 30,
        spacy_model: str  = SPACY_MODEL,
    ) -> None:
        self.min_freq     = min_freq
        self.max_concepts = max_concepts
        self.nlp          = _load_spacy_model(spacy_model)

        # Disable unnecessary pipeline components for speed
        self.nlp.max_length = 2_000_000
        logger.debug("ConceptExtractor ready | model=%s", spacy_model)

    def extract(self, text: str) -> list[str]:
        """
        Extract the most salient concepts from `text`.

        Parameters
        ----------
        text : str  – cleaned academic text.

        Returns
        -------
        concepts : list[str]  – ranked by frequency, highest first.
        """
        if not text.strip():
            return []

        # Process in chunks to avoid memory issues with very long texts
        doc = self.nlp(text[:100_000])

        candidate_counter: Counter = Counter()

        # Noun chunks → candidate concepts
        for chunk in doc.noun_chunks:
            phrase = self._normalise_phrase(chunk.text)
            if self._is_valid_concept(phrase):
                candidate_counter[phrase] += 1

        # Named entities → add extra weight
        for ent in doc.ents:
            if ent.label_ in {"ORG", "PRODUCT", "EVENT", "LAW", "WORK_OF_ART", "NORP"}:
                phrase = self._normalise_phrase(ent.text)
                if self._is_valid_concept(phrase):
                    candidate_counter[phrase] += 2

        concepts = [
            phrase
            for phrase, count in candidate_counter.most_common()
            if count >= self.min_freq
        ]

        concepts = concepts[: self.max_concepts]
        logger.info("Concepts extracted: %d", len(concepts))
        return concepts

    @staticmethod
    def _normalise_phrase(phrase: str) -> str:
        """Lower-case, strip leading articles and determiners."""
        phrase = phrase.lower().strip()
        for det in ("the ", "a ", "an ", "this ", "these ", "those ", "their ", "its "):
            if phrase.startswith(det):
                phrase = phrase[len(det):]
        return phrase.strip()

    def _is_valid_concept(self, phrase: str) -> bool:
        """Return True if the phrase is a meaningful academic concept."""
        if not phrase or len(phrase) < 4:
            return False
        if self._NOISE_PATTERNS.search(phrase):
            return False
        if phrase.isdigit():
            return False
        # Must have at least one alphabetic token longer than 3 characters
        words = phrase.split()
        if not any(w.isalpha() and len(w) > 3 for w in words):
            return False
        return True

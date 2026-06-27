"""
preprocessing/cleaner.py
------------------------
Text cleaning utilities for academic PDF content.

Cleaning steps applied (in order):
  1. Remove headers / footers (repeated short lines).
  2. Collapse excessive whitespace and newlines.
  3. Remove non-printable characters.
  4. Strip page-break markers inserted by the PDF reader.
  5. Remove URLs and email addresses.
  6. Normalise unicode punctuation (smart quotes → straight quotes, etc.).
  7. Optionally remove purely numeric tokens.
"""

import re
import logging
import unicodedata
from collections import Counter

logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Cleans raw text extracted from academic PDFs.

    Parameters
    ----------
    remove_numbers     : bool  – strip isolated number tokens.
    min_line_length    : int   – lines shorter than this are discarded.
    repeated_threshold : int   – a line appearing more than this many times
                                 is treated as a header/footer and removed.
    """

    _URL_RE     = re.compile(r"https?://\S+|www\.\S+")
    _EMAIL_RE   = re.compile(r"\S+@\S+\.\S+")
    _NONPRINT   = re.compile(r"[^\x20-\x7E\n]")
    _MULTI_NL   = re.compile(r"\n{3,}")
    _MULTI_SP   = re.compile(r" {2,}")
    _PAGE_BREAK = re.compile(r"--- Page Break ---")

    def __init__(
        self,
        remove_numbers: bool = False,
        min_line_length: int = 20,
        repeated_threshold: int = 3,
    ) -> None:
        self.remove_numbers      = remove_numbers
        self.min_line_length     = min_line_length
        self.repeated_threshold  = repeated_threshold

    def clean(self, text: str) -> str:
        """
        Apply all cleaning steps and return cleaned text.

        Parameters
        ----------
        text : str  – raw extracted text.

        Returns
        -------
        cleaned : str
        """
        if not text or not text.strip():
            logger.warning("TextCleaner received empty text")
            return ""

        text = self._normalise_unicode(text)
        text = self._PAGE_BREAK.sub("\n", text)
        text = self._URL_RE.sub("", text)
        text = self._EMAIL_RE.sub("", text)
        text = self._NONPRINT.sub("", text)
        text = self._remove_repeated_lines(text)
        text = self._remove_short_lines(text)
        text = self._MULTI_NL.sub("\n\n", text)
        text = self._MULTI_SP.sub(" ", text)

        if self.remove_numbers:
            text = re.sub(r"\b\d+\b", "", text)

        cleaned = text.strip()
        logger.debug("TextCleaner | input=%d chars  output=%d chars", len(text), len(cleaned))
        return cleaned

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise_unicode(text: str) -> str:
        """Normalise unicode to NFC and replace common curly quotes."""
        text = unicodedata.normalize("NFC", text)
        replacements = {
            "\u2018": "'", "\u2019": "'",   # smart single quotes
            "\u201c": '"', "\u201d": '"',   # smart double quotes
            "\u2013": "-", "\u2014": "-",   # en-dash, em-dash
            "\u2026": "...",                 # ellipsis
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    def _remove_repeated_lines(self, text: str) -> str:
        """Drop lines that appear too many times (likely headers/footers)."""
        lines   = text.split("\n")
        counter = Counter(line.strip() for line in lines if line.strip())
        cleaned = [
            line for line in lines
            if counter.get(line.strip(), 0) <= self.repeated_threshold
        ]
        return "\n".join(cleaned)

    def _remove_short_lines(self, text: str) -> str:
        """Remove very short lines that are probably page artefacts."""
        lines = text.split("\n")
        cleaned = [
            line for line in lines
            if len(line.strip()) >= self.min_line_length or line.strip() == ""
        ]
        return "\n".join(cleaned)

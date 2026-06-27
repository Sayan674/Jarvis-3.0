"""
preprocessing/tokenizer.py
--------------------------
NLP preprocessing pipeline:
  - Sentence tokenisation (NLTK punkt)
  - Word tokenisation (NLTK word_tokenize)
  - Stopword removal
  - Lemmatisation (WordNetLemmatizer)

Returns both a flat list of tokens and a list of tokenised sentences.
"""

import logging
from dataclasses import dataclass, field
from functools import lru_cache

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from config import NLTK_STOPWORDS_LANG, MAX_SENTENCE_LEN

logger = logging.getLogger(__name__)

# Download required NLTK data once
_NLTK_RESOURCES = [
    ("tokenizers/punkt",          "punkt"),
    ("tokenizers/punkt_tab",      "punkt_tab"),
    ("corpora/stopwords",         "stopwords"),
    ("corpora/wordnet",           "wordnet"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
]

for resource_path, resource_name in _NLTK_RESOURCES:
    try:
        nltk.data.find(resource_path)
    except LookupError:
        logger.info("Downloading NLTK resource: %s", resource_name)
        nltk.download(resource_name, quiet=True)


@dataclass
class TokenisedDocument:
    """Container for all tokenisation outputs."""
    raw_sentences: list[str]              = field(default_factory=list)
    tokenised_sentences: list[list[str]]  = field(default_factory=list)
    all_tokens: list[str]                 = field(default_factory=list)
    filtered_tokens: list[str]            = field(default_factory=list)
    lemmatised_tokens: list[str]          = field(default_factory=list)


class NLPTokeniser:
    """
    Full NLP preprocessing pipeline.

    Parameters
    ----------
    language        : str   – NLTK stopwords language.
    max_sent_len    : int   – sentences longer than this (in tokens) are trimmed.
    keep_pos        : set   – POS tags to keep (None ⟹ keep everything).
    """

    def __init__(
        self,
        language: str = NLTK_STOPWORDS_LANG,
        max_sent_len: int = MAX_SENTENCE_LEN,
        keep_pos: set | None = None,
    ) -> None:
        self.language     = language
        self.max_sent_len = max_sent_len
        self.keep_pos     = keep_pos
        self.lemmatiser   = WordNetLemmatizer()
        self._stopwords   = set(stopwords.words(language))

        logger.debug(
            "NLPTokeniser init | language=%s  max_sent_len=%d", language, max_sent_len
        )

    def process(self, text: str) -> TokenisedDocument:
        """
        Run the full preprocessing pipeline on `text`.

        Parameters
        ----------
        text : str  – cleaned document text.

        Returns
        -------
        TokenisedDocument
        """
        doc = TokenisedDocument()

        # 1. Sentence tokenisation
        doc.raw_sentences = sent_tokenize(text)
        logger.debug("Sentences found: %d", len(doc.raw_sentences))

        # 2. Word tokenisation per sentence
        for sent in doc.raw_sentences:
            tokens = word_tokenize(sent.lower())
            tokens = tokens[: self.max_sent_len]
            doc.tokenised_sentences.append(tokens)

        # 3. Flatten to all tokens
        doc.all_tokens = [t for sent in doc.tokenised_sentences for t in sent]

        # 4. Stopword removal + punctuation filter
        doc.filtered_tokens = [
            t for t in doc.all_tokens
            if t.isalpha() and t not in self._stopwords
        ]

        # 5. Lemmatisation
        doc.lemmatised_tokens = [
            self.lemmatiser.lemmatize(t) for t in doc.filtered_tokens
        ]

        logger.debug(
            "Tokenisation complete | all=%d  filtered=%d  lemmatised=%d",
            len(doc.all_tokens),
            len(doc.filtered_tokens),
            len(doc.lemmatised_tokens),
        )
        return doc

    def sentences_to_tokens(self, sentences: list[str]) -> list[list[str]]:
        """Tokenise a list of sentences without full pipeline (useful for encoding)."""
        result = []
        for sent in sentences:
            tokens = word_tokenize(sent.lower())
            tokens = [t for t in tokens if t.isalpha()]
            result.append(tokens)
        return result

"""
generators/summary.py
---------------------
Automated text summarisation using the trained Seq2Seq (LSTM + Attention) model.

When a trained model checkpoint is available it is loaded; otherwise the
summariser falls back to an extractive approach (TextRank-style sentence
scoring) so the application remains usable without a trained model.

The module exposes:
  SummaryGenerator.generate(text, max_sentences) → str
"""

import logging
import math
from collections import Counter

import torch

from models.seq2seq import Seq2SeqModel, SimpleVocabulary
from preprocessing.tokenizer import NLPTokeniser
from config import MAX_INPUT_LEN, MAX_OUTPUT_LEN, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT

logger = logging.getLogger(__name__)


def _sentence_score(sentence_tokens: list[str], tf: dict[str, float]) -> float:
    """Score a sentence by the sum of its token TF values (extractive baseline)."""
    if not sentence_tokens:
        return 0.0
    return sum(tf.get(t, 0.0) for t in sentence_tokens) / len(sentence_tokens)


def _term_frequencies(tokens: list[str]) -> dict[str, float]:
    """Compute normalised term frequencies."""
    counter = Counter(tokens)
    max_f   = max(counter.values()) if counter else 1
    return {token: count / max_f for token, count in counter.items()}


class SummaryGenerator:
    """
    Generates abstractive summaries using the Seq2Seq model, with an
    extractive TextRank-style fallback when no checkpoint is available.

    Parameters
    ----------
    vocab          : SimpleVocabulary  – pre-built vocabulary (optional).
    checkpoint_path: str               – path to a saved model state dict.
    device         : str               – "cpu" or "cuda".
    """

    def __init__(
        self,
        vocab: SimpleVocabulary | None = None,
        checkpoint_path: str | None    = None,
        device: str = "cpu",
    ) -> None:
        self.tokeniser       = NLPTokeniser()
        self.vocab           = vocab
        self.device          = device
        self.model: Seq2SeqModel | None = None

        if vocab is not None:
            self._build_model(vocab, checkpoint_path)

        logger.debug(
            "SummaryGenerator init | model=%s  device=%s",
            "loaded" if self.model else "extractive-fallback",
            device,
        )

    def _build_model(
        self,
        vocab: SimpleVocabulary,
        checkpoint_path: str | None,
    ) -> None:
        """Instantiate the Seq2Seq model and optionally load weights."""
        self.model = Seq2SeqModel(
            vocab_size=len(vocab),
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
            pad_idx=vocab.pad_idx,
            sos_idx=vocab.sos_idx,
            eos_idx=vocab.eos_idx,
        ).to(self.device)

        if checkpoint_path:
            try:
                state = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state)
                logger.info("Seq2Seq checkpoint loaded: %s", checkpoint_path)
            except Exception as exc:
                logger.warning("Could not load checkpoint: %s", exc)

    def generate(self, text: str, max_sentences: int = 5) -> str:
        """
        Produce a summary of `text`.

        If a Seq2Seq model is available the summary is generated
        abstractively; otherwise extractive scoring is used.

        Parameters
        ----------
        text          : str  – cleaned document text.
        max_sentences : int  – target summary length in sentences.

        Returns
        -------
        summary : str
        """
        if not text.strip():
            return "No text provided for summarisation."

        doc = self.tokeniser.process(text)

        if self.model is not None and self.vocab is not None:
            return self._abstractive_summary(doc.raw_sentences, max_sentences)
        else:
            return self._extractive_summary(
                doc.raw_sentences,
                doc.tokenised_sentences,
                doc.lemmatised_tokens,
                max_sentences,
            )

    # ── abstractive (Seq2Seq) ─────────────────────────────────────────────────

    def _abstractive_summary(
        self, sentences: list[str], max_sentences: int
    ) -> str:
        """Use the Seq2Seq model to generate a summary token sequence."""
        assert self.model is not None and self.vocab is not None

        # Join first MAX_INPUT_LEN tokens into an input sequence
        input_tokens = []
        for sent in sentences:
            input_tokens.extend(sent.lower().split())
            if len(input_tokens) >= MAX_INPUT_LEN:
                break
        input_tokens = input_tokens[:MAX_INPUT_LEN]

        src_ids = self.vocab.encode(input_tokens)
        src_ids += [self.vocab.pad_idx] * (MAX_INPUT_LEN - len(src_ids))
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)

        generated = self.model.generate(src_tensor, max_len=MAX_OUTPUT_LEN)[0]
        words = self.vocab.decode(generated)
        summary = " ".join(words).capitalize()
        if not summary.endswith("."):
            summary += "."
        return summary

    # ── extractive (TextRank-inspired) ────────────────────────────────────────

    def _extractive_summary(
        self,
        raw_sentences: list[str],
        tokenised_sentences: list[list[str]],
        all_tokens: list[str],
        max_sentences: int,
    ) -> str:
        """Score sentences by TF and return the top-ranked ones in order."""
        if not raw_sentences:
            return ""

        tf     = _term_frequencies(all_tokens)
        scores = [
            (i, _sentence_score(toks, tf))
            for i, toks in enumerate(tokenised_sentences)
        ]

        # Keep the best sentences in original order
        top_indices = sorted(
            [i for i, _ in sorted(scores, key=lambda x: -x[1])[:max_sentences]]
        )
        summary_sents = [raw_sentences[i] for i in top_indices]
        return " ".join(summary_sents)

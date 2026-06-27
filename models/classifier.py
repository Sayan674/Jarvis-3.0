"""
models/classifier.py
--------------------
Two lightweight neural-network classifiers:

1. SubjectClassifier  – predicts the academic subject of a document
                        (Physics / Chemistry / Mathematics /
                         Mechanical Engineering / Computer Science).

2. DifficultyClassifier – predicts document difficulty
                          (Easy / Medium / Hard).

Both take a fixed-size TF-IDF feature vector as input and pass it through
a small feed-forward network with batch-normalisation and dropout.
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from config import SUBJECT_LABELS, DIFFICULTY_LABELS

logger = logging.getLogger(__name__)


class _FFNClassifier(nn.Module):
    """Reusable feed-forward classifier backbone."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SubjectClassifier:
    """
    Classifies documents into academic subjects.

    Uses a TF-IDF vectoriser (fitted on domain keyword lists) plus a
    feed-forward neural network.

    Parameters
    ----------
    tfidf_max_features : int   – vocabulary size for TF-IDF
    hidden_dim         : int   – hidden layer size
    """

    DOMAIN_SEEDS: dict[str, list[str]] = {
        "Physics": [
            "force", "mass", "acceleration", "velocity", "momentum", "energy",
            "quantum", "wave", "particle", "gravity", "friction", "thermodynamics",
            "electromagnetism", "optics", "relativity", "photon", "electron",
        ],
        "Chemistry": [
            "atom", "molecule", "bond", "reaction", "element", "compound",
            "acid", "base", "catalyst", "oxidation", "reduction", "entropy",
            "enthalpy", "organic", "polymer", "ion", "electron", "valence",
        ],
        "Mathematics": [
            "theorem", "proof", "equation", "integral", "derivative", "matrix",
            "vector", "function", "limit", "series", "probability", "statistics",
            "differential", "algebra", "geometry", "topology", "convergence",
        ],
        "Mechanical Engineering": [
            "stress", "strain", "torque", "vibration", "material", "bearing",
            "gear", "fluid", "thermodynamics", "heat", "machine", "mechanism",
            "fatigue", "fracture", "welding", "casting", "machining", "cad",
        ],
        "Computer Science": [
            "algorithm", "data", "structure", "complexity", "network", "operating",
            "database", "compiler", "machine", "learning", "neural", "graph",
            "recursion", "sorting", "hashing", "memory", "process", "thread",
        ],
    }

    def __init__(
        self,
        tfidf_max_features: int = 500,
        hidden_dim: int = 128,
    ) -> None:
        self.tfidf_max_features = tfidf_max_features
        self.hidden_dim         = hidden_dim
        self.label_encoder      = LabelEncoder()
        self.vectoriser: Optional[TfidfVectorizer] = None
        self.model: Optional[_FFNClassifier]       = None
        self._fitted                               = False

        self.label_encoder.fit(SUBJECT_LABELS)
        logger.debug("SubjectClassifier created | labels=%s", SUBJECT_LABELS)

    def _build_seed_corpus(self) -> tuple[list[str], list[str]]:
        """Create a small synthetic corpus from domain keyword seeds."""
        texts, labels = [], []
        for subject, words in self.DOMAIN_SEEDS.items():
            # Create several short documents from overlapping keyword groups
            for i in range(0, len(words), 4):
                chunk = words[i : i + 6]
                texts.append(" ".join(chunk * 3))
                labels.append(subject)
        return texts, labels

    def fit(self, texts: Optional[list[str]] = None) -> None:
        """
        Fit the TF-IDF vectoriser and train the classifier.

        If `texts` is None the classifier is trained on the built-in
        seed corpus (useful when no labelled data is available).
        """
        seed_texts, seed_labels = self._build_seed_corpus()

        if texts:
            all_texts  = seed_texts + texts
            all_labels = seed_labels + [self._guess_label(t) for t in texts]
        else:
            all_texts  = seed_texts
            all_labels = seed_labels

        self.vectoriser = TfidfVectorizer(
            max_features=self.tfidf_max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        X = self.vectoriser.fit_transform(all_texts).toarray().astype(np.float32)
        y = self.label_encoder.transform(all_labels)

        input_dim   = X.shape[1]
        num_classes = len(SUBJECT_LABELS)

        self.model = _FFNClassifier(input_dim, self.hidden_dim, num_classes)

        X_tensor = torch.tensor(X)
        y_tensor = torch.tensor(y, dtype=torch.long)

        optimiser = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(50):
            optimiser.zero_grad()
            logits = self.model(X_tensor)
            loss   = criterion(logits, y_tensor)
            loss.backward()
            optimiser.step()
            if epoch % 10 == 0:
                logger.debug("SubjectClassifier training epoch %d | loss=%.4f", epoch, loss.item())

        self._fitted = True
        logger.info("SubjectClassifier trained | input_dim=%d  classes=%d", input_dim, num_classes)

    def _guess_label(self, text: str) -> str:
        """Heuristic label for unlabelled text (keyword counting)."""
        text_lower = text.lower()
        scores = {
            subject: sum(word in text_lower for word in words)
            for subject, words in self.DOMAIN_SEEDS.items()
        }
        return max(scores, key=lambda k: scores[k])

    @torch.no_grad()
    def predict(self, text: str) -> tuple[str, dict[str, float]]:
        """
        Returns
        -------
        predicted_label : str
        probabilities   : {label: probability}
        """
        if not self._fitted:
            self.fit()

        assert self.vectoriser is not None and self.model is not None
        self.model.eval()

        x = self.vectoriser.transform([text]).toarray().astype(np.float32)
        x_t = torch.tensor(x)
        probs = torch.softmax(self.model(x_t), dim=-1).squeeze().numpy()

        label_idx  = int(probs.argmax())
        pred_label = self.label_encoder.inverse_transform([label_idx])[0]
        prob_dict  = {
            self.label_encoder.inverse_transform([i])[0]: float(p)
            for i, p in enumerate(probs)
        }
        return pred_label, prob_dict


class DifficultyClassifier:
    """
    Predicts document difficulty (Easy / Medium / Hard) from hand-crafted
    readability features:
      - average sentence length
      - average word length
      - type–token ratio (lexical diversity)
      - proportion of long words (> 6 chars)
      - number of unique concepts per 100 tokens

    A small feed-forward network is trained on a synthetic dataset generated
    from these feature distributions.
    """

    def __init__(self, hidden_dim: int = 64) -> None:
        self.hidden_dim    = hidden_dim
        self.model: Optional[_FFNClassifier] = None
        self.label_encoder = LabelEncoder()
        self._fitted       = False

        self.label_encoder.fit(DIFFICULTY_LABELS)
        logger.debug("DifficultyClassifier created | labels=%s", DIFFICULTY_LABELS)

    def _extract_features(
        self,
        text: str,
        num_concepts: int = 0,
    ) -> np.ndarray:
        """Extract 5 scalar readability features from raw text."""
        import re
        sentences = [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]
        words     = text.split()

        avg_sent_len  = np.mean([len(s.split()) for s in sentences]) if sentences else 0
        avg_word_len  = np.mean([len(w) for w in words]) if words else 0
        ttr           = len(set(words)) / len(words) if words else 0
        long_word_pct = sum(1 for w in words if len(w) > 6) / len(words) if words else 0
        concepts_per  = (num_concepts / max(len(words), 1)) * 100

        return np.array(
            [avg_sent_len, avg_word_len, ttr, long_word_pct, concepts_per],
            dtype=np.float32,
        )

    def _build_synthetic_data(self) -> tuple[np.ndarray, list[str]]:
        """Generate synthetic feature vectors for each difficulty level."""
        np.random.seed(42)
        n = 200
        easy   = np.column_stack([
            np.random.normal(12, 2, n),   # short sentences
            np.random.normal(4.5, 0.5, n),
            np.random.uniform(0.4, 0.6, n),
            np.random.uniform(0.05, 0.15, n),
            np.random.uniform(1, 5, n),
        ])
        medium = np.column_stack([
            np.random.normal(18, 3, n),
            np.random.normal(5.5, 0.7, n),
            np.random.uniform(0.55, 0.75, n),
            np.random.uniform(0.15, 0.30, n),
            np.random.uniform(5, 12, n),
        ])
        hard   = np.column_stack([
            np.random.normal(25, 4, n),
            np.random.normal(7.0, 1.0, n),
            np.random.uniform(0.70, 0.90, n),
            np.random.uniform(0.30, 0.55, n),
            np.random.uniform(12, 25, n),
        ])
        X = np.vstack([easy, medium, hard]).astype(np.float32)
        y = ["Easy"] * n + ["Medium"] * n + ["Hard"] * n
        return X, y

    def fit(self) -> None:
        X, y = self._build_synthetic_data()
        y_enc = self.label_encoder.transform(y)

        self.model = _FFNClassifier(
            input_dim=5,
            hidden_dim=self.hidden_dim,
            num_classes=len(DIFFICULTY_LABELS),
        )

        X_t = torch.tensor(X)
        y_t = torch.tensor(y_enc, dtype=torch.long)

        optimiser = torch.optim.Adam(self.model.parameters(), lr=5e-3)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(80):
            optimiser.zero_grad()
            loss = criterion(self.model(X_t), y_t)
            loss.backward()
            optimiser.step()
            if epoch % 20 == 0:
                logger.debug("DifficultyClassifier epoch %d | loss=%.4f", epoch, loss.item())

        self._fitted = True
        logger.info("DifficultyClassifier trained")

    @torch.no_grad()
    def predict(self, text: str, num_concepts: int = 0) -> tuple[str, dict[str, float]]:
        if not self._fitted:
            self.fit()

        assert self.model is not None
        self.model.eval()

        feats = self._extract_features(text, num_concepts)
        x_t   = torch.tensor(feats).unsqueeze(0)
        probs = torch.softmax(self.model(x_t), dim=-1).squeeze().numpy()

        label_idx  = int(probs.argmax())
        pred_label = self.label_encoder.inverse_transform([label_idx])[0]
        prob_dict  = {
            self.label_encoder.inverse_transform([i])[0]: float(p)
            for i, p in enumerate(probs)
        }
        return pred_label, prob_dict

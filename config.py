"""
config.py
---------
Central configuration for Jarvis 3.0.
All hyperparameters, paths, and constants live here so nothing is hard-coded elsewhere.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── NLP ──────────────────────────────────────────────────────────────────────
SPACY_MODEL         = "en_core_web_sm"
NLTK_STOPWORDS_LANG = "english"
MAX_SENTENCE_LEN    = 50          # tokens – longer sentences are trimmed
MIN_CONCEPT_FREQ    = 2           # a noun-phrase must appear ≥ this many times

# ─── Seq2Seq Model ────────────────────────────────────────────────────────────
VOCAB_SIZE      = 10_000
EMBED_DIM       = 128
HIDDEN_DIM      = 256
NUM_LAYERS      = 2
DROPOUT         = 0.3
TEACHER_FORCING = 0.5             # probability during training

MAX_INPUT_LEN   = 200             # encoder tokens
MAX_OUTPUT_LEN  = 80              # decoder tokens

# ─── Document Classifier ──────────────────────────────────────────────────────
SUBJECT_LABELS = [
    "Physics",
    "Chemistry",
    "Mathematics",
    "Mechanical Engineering",
    "Computer Science",
]

DIFFICULTY_LABELS = ["Easy", "Medium", "Hard"]

# ─── Study Planner ────────────────────────────────────────────────────────────
DAILY_STUDY_HOURS = 2             # assumed hours a student can study per day

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL  = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Jarvis 3.0 – Deep Learning Powered Study Assistant

> An end-to-end NLP pipeline that transforms academic PDFs into personalised
> study materials using Seq2Seq LSTM + Attention deep learning.

---

## Overview

Jarvis 3.0 is an intelligent study assistant built from scratch with **PyTorch**
and core NLP libraries. Feed it any academic PDF and it automatically:

- Extracts and cleans the text.
- Runs a full NLP preprocessing pipeline (tokenisation, lemmatisation).
- Identifies key concepts using spaCy noun-chunk analysis.
- Classifies the document's **subject** and **difficulty** using neural-network classifiers.
- Generates a concise **summary** via a Seq2Seq LSTM + Attention model.
- Produces **flashcards**, **MCQs**, and **viva questions** for active recall.
- Builds a **personalised day-by-day study plan** calibrated to difficulty and document size.

---

## Architecture

```
PDF Input
    │
    ▼
┌─────────────────────────┐
│   PDFReader (PyMuPDF)   │  Extract raw text
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│      TextCleaner        │  Remove noise, normalise unicode
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│     NLPTokeniser        │  Sentence → word tokenisation
│  (NLTK punkt + WordNet) │  Stopword removal + Lemmatisation
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   ConceptExtractor      │  spaCy noun chunks + NER
│       (spaCy)           │
└─────────────────────────┘
    │
    ├──────────────────────────────────────────────────────┐
    ▼                                                      ▼
┌──────────────────────┐                    ┌──────────────────────────┐
│  SubjectClassifier   │                    │  DifficultyClassifier    │
│  (TF-IDF + FFN)      │                    │  (Readability + FFN)     │
└──────────────────────┘                    └──────────────────────────┘
    │                                                      │
    └──────────────────┬───────────────────────────────────┘
                       ▼
        ┌──────────────────────────────────────┐
        │          Seq2Seq Model               │
        │   ┌──────────────────────────────┐   │
        │   │  LSTMEncoder (bidirectional) │   │
        │   └───────────────┬──────────────┘   │
        │                   │ encoder outputs   │
        │   ┌───────────────▼──────────────┐   │
        │   │   BahdanauAttention          │   │
        │   └───────────────┬──────────────┘   │
        │                   │ context vector    │
        │   ┌───────────────▼──────────────┐   │
        │   │   LSTMDecoder                │   │
        │   └──────────────────────────────┘   │
        └──────────────────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────────────────┐
        │         Content Generators           │
        │   Summary  │ Flashcards │ MCQ │ Viva │
        └──────────────────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────────────────┐
        │         Study Planner                │
        │   Day-by-day personalised schedule   │
        └──────────────────────────────────────┘
                       │
                       ▼
                 outputs/  (txt + json)
```

---

## Features

| Feature | Description |
|---|---|
| PDF ingestion | Multi-page, multi-file support via PyMuPDF |
| NLP pipeline | Sentence tokenisation → word tokenisation → stopword removal → lemmatisation |
| Concept extraction | spaCy noun-chunk + NER frequency analysis |
| Subject classification | TF-IDF + FFN neural classifier (5 subjects) |
| Difficulty prediction | Readability features + FFN neural classifier (Easy/Medium/Hard) |
| Seq2Seq summarisation | Bidirectional LSTM encoder + Bahdanau attention + LSTM decoder |
| Flashcards | Concept-anchored definition extraction |
| MCQs | Fill-in-the-blank with TF-IDF distractor selection |
| Viva questions | 5 question types: definition, explanation, comparison, application, analysis |
| Study planner | Difficulty-aware day-by-day schedule with technique recommendations |

---

## Folder Structure

```
Jarvis-3.0/
│
├── README.md
├── requirements.txt
├── main.py               ← CLI entry point
├── config.py             ← All hyperparameters and paths
│
├── models/
│   ├── attention.py      ← Bahdanau Attention
│   ├── encoder.py        ← Bidirectional LSTM Encoder
│   ├── decoder.py        ← LSTM Decoder
│   ├── seq2seq.py        ← Full Seq2Seq model + vocabulary
│   └── classifier.py     ← Subject & Difficulty classifiers
│
├── preprocessing/
│   ├── pdf_reader.py     ← PyMuPDF extraction
│   ├── cleaner.py        ← Text cleaning
│   ├── tokenizer.py      ← NLP tokenisation pipeline
│   └── concept_extractor.py ← spaCy concept mining
│
├── generators/
│   ├── summary.py        ← Seq2Seq / extractive summary
│   ├── flashcards.py     ← Flashcard generation
│   ├── mcq.py            ← Multiple Choice Questions
│   └── viva.py           ← Viva question generation
│
├── planner/
│   └── study_planner.py  ← Personalised study schedule
│
├── utils/
│   ├── logger.py         ← Centralised logging
│   └── output_writer.py  ← Save results to disk
│
├── outputs/              ← Generated study materials (git-ignored)
└── assets/               ← Screenshots and diagrams
```

---

## Installation

**Prerequisites:** Python 3.10+

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Jarvis-3.0.git
cd Jarvis-3.0

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the spaCy English model
python -m spacy download en_core_web_sm
```

---

## Usage

### Quick demo (no PDF required)

```bash
python main.py --demo
```

### Process a single PDF

```bash
python main.py --pdf path/to/lecture_notes.pdf
```

### Process multiple PDFs

```bash
python main.py --pdf chapter1.pdf --pdf chapter2.pdf
```

### Adjust generation limits

```bash
python main.py --pdf notes.pdf --max-concepts 30 --max-mcqs 20 --max-viva 25 --max-cards 25
```

All outputs are saved to `outputs/` as timestamped `.txt` and `.json` files.

---

## Deep Learning Details

### Seq2Seq Model

| Component | Design |
|---|---|
| Encoder | 2-layer **bidirectional LSTM**, hidden dim 256, embed dim 128 |
| Attention | **Bahdanau (additive)** attention with 128-dim projection |
| Decoder | 2-layer LSTM, input = [embedding ; context vector] |
| Vocabulary | 10,000 most frequent tokens + 4 special tokens |
| Training | Teacher-forcing (ratio 0.5), cross-entropy loss, Adam |

### Classifiers

Both `SubjectClassifier` and `DifficultyClassifier` use:

- A **TF-IDF / readability feature** frontend.
- A **feed-forward neural network** (Linear → BatchNorm → ReLU → Dropout) × 2 layers.
- Trained in-process on domain seed corpora (no external datasets needed).

---

## Screenshots

> _Add screenshots of terminal output and generated files here._

`assets/demo_output.png` – terminal output after running demo mode  
`assets/study_plan.png`  – sample personalised study plan  
`assets/mcqs.png`        – sample generated MCQs  

---

## Future Improvements

- Train the Seq2Seq model on a real abstractive summarisation dataset (CNN/DailyMail).
- Add a Streamlit web UI for drag-and-drop PDF upload.
- Implement ROUGE score evaluation for generated summaries.
- Add support for image-based PDFs via OCR (Tesseract).
- Export flashcards to Anki-compatible `.apkg` format.
- Multi-language support via multilingual spaCy models.

---

## License

MIT License – see `LICENSE` for details.

---

*Built with PyTorch, NLTK, spaCy, and PyMuPDF.*  
*No paid APIs. No proprietary services. Everything runs locally.*

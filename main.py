"""
main.py
-------
Jarvis 3.0 – Deep Learning Powered Study Assistant
CLI entry point.

Usage
-----
    python main.py --pdf path/to/document.pdf [--pdf path/to/another.pdf]
    python main.py --pdf lecture_notes.pdf --max-concepts 25 --max-mcqs 10
    python main.py --demo      # runs on a built-in sample text (no PDF needed)
"""

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

from utils.logger import setup_logging
setup_logging()

logger = logging.getLogger(__name__)

from preprocessing.pdf_reader      import PDFReader
from preprocessing.cleaner         import TextCleaner
from preprocessing.tokenizer       import NLPTokeniser
from preprocessing.concept_extractor import ConceptExtractor
from generators.summary            import SummaryGenerator
from generators.flashcards         import FlashcardGenerator
from generators.mcq                import MCQGenerator
from generators.viva               import VivaQuestionGenerator
from models.classifier             import SubjectClassifier, DifficultyClassifier
from planner.study_planner         import StudyPlanner
from utils.output_writer           import OutputWriter


# ── Sample text for demo mode ─────────────────────────────────────────────────

_DEMO_TEXT = """
Newton's laws of motion form the foundation of classical mechanics.
The first law states that an object at rest remains at rest unless acted upon by an
external force, which describes the concept of inertia.
The second law establishes the relationship between force, mass, and acceleration:
F = ma, where F is the net force, m is the mass of the object, and a is its acceleration.
The third law states that for every action there is an equal and opposite reaction.

Thermodynamics is the study of heat, work, and energy transformations.
The first law of thermodynamics is a statement of energy conservation: energy can
neither be created nor destroyed, only transformed from one form to another.
The second law introduces the concept of entropy, which always increases in an isolated system.
Heat engines, refrigerators, and heat pumps are practical applications of thermodynamic cycles.
The Carnot cycle represents the most efficient possible heat engine operating between two
temperature reservoirs.

Fluid mechanics deals with the behaviour of fluids at rest (fluid statics) and in motion
(fluid dynamics). Bernoulli's equation relates pressure, velocity, and height in a flowing fluid.
The Reynolds number is a dimensionless quantity used to predict flow patterns and the transition
from laminar to turbulent flow. Viscosity is the resistance of a fluid to deformation under shear stress.
"""


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(
    text: str,
    doc_name: str,
    max_concepts: int,
    max_mcqs: int,
    max_viva: int,
    max_cards: int,
) -> dict:
    """
    Execute the complete NLP + DL pipeline on `text`.

    Returns a dictionary containing all generated study materials.
    """
    logger.info("=" * 60)
    logger.info("Starting Jarvis 3.0 pipeline for: %s", doc_name)

    writer = OutputWriter()

    # ── Step 1: Clean ──────────────────────────────────────────────────────
    logger.info("[1/8] Cleaning extracted text …")
    cleaner      = TextCleaner()
    cleaned_text = cleaner.clean(text)
    word_count   = len(cleaned_text.split())
    logger.info("Word count after cleaning: %d", word_count)

    # ── Step 2: Tokenise ───────────────────────────────────────────────────
    logger.info("[2/8] Running NLP preprocessing pipeline …")
    tokeniser = NLPTokeniser()
    doc       = tokeniser.process(cleaned_text)
    logger.info(
        "Sentences=%d  tokens=%d  lemmatised=%d",
        len(doc.raw_sentences),
        len(doc.all_tokens),
        len(doc.lemmatised_tokens),
    )

    # ── Step 3: Concept Extraction ─────────────────────────────────────────
    logger.info("[3/8] Extracting key concepts …")
    extractor = ConceptExtractor(max_concepts=max_concepts)
    concepts  = extractor.extract(cleaned_text)
    logger.info("Concepts: %s", concepts[:10])

    # ── Step 4: Document Classification ───────────────────────────────────
    logger.info("[4/8] Classifying subject …")
    subject_clf = SubjectClassifier()
    subject_clf.fit()
    subject, subject_probs = subject_clf.predict(cleaned_text)
    logger.info("Predicted subject: %s", subject)

    # ── Step 5: Difficulty Prediction ──────────────────────────────────────
    logger.info("[5/8] Predicting difficulty …")
    diff_clf = DifficultyClassifier()
    diff_clf.fit()
    difficulty, diff_probs = diff_clf.predict(cleaned_text, num_concepts=len(concepts))
    logger.info("Predicted difficulty: %s", difficulty)

    # ── Step 6: Generate Summary ───────────────────────────────────────────
    logger.info("[6/8] Generating summary (Seq2Seq extractive mode) …")
    summariser = SummaryGenerator()   # no trained checkpoint → extractive fallback
    summary    = summariser.generate(cleaned_text, max_sentences=6)

    # ── Step 7: Generate Study Materials ──────────────────────────────────
    logger.info("[7/8] Generating flashcards, MCQs, viva questions …")

    fc_gen    = FlashcardGenerator()
    flashcards = fc_gen.generate(cleaned_text, concepts, max_cards=max_cards)

    mcq_gen  = MCQGenerator()
    mcqs     = mcq_gen.generate(doc.raw_sentences, concepts, max_questions=max_mcqs)

    viva_gen = VivaQuestionGenerator()
    viva_qs  = viva_gen.generate(concepts, subject=subject, max_questions=max_viva)

    # ── Step 8: Study Planner ─────────────────────────────────────────────
    logger.info("[8/8] Building personalised study plan …")
    planner = StudyPlanner()
    plan    = planner.create_plan(
        subject=subject,
        difficulty=difficulty,
        concepts=concepts,
        word_count=word_count,
    )

    # ── Serialise ─────────────────────────────────────────────────────────
    plan_dict = {
        "subject":          plan.subject,
        "difficulty":       plan.difficulty,
        "total_concepts":   plan.total_concepts,
        "total_days":       plan.total_days,
        "total_hours":      plan.total_hours,
        "recommended_tips": plan.recommended_tips,
        "days": [
            {
                "day_number":    d.day_number,
                "total_minutes": d.total_minutes,
                "sessions": [
                    {
                        "topic":        s.topic,
                        "duration_min": s.duration_min,
                        "technique":    s.technique,
                    }
                    for s in d.sessions
                ],
            }
            for d in plan.days
        ],
    }

    full_report = {
        "document":         doc_name,
        "word_count":       word_count,
        "num_sentences":    len(doc.raw_sentences),
        "subject":          subject,
        "subject_probs":    subject_probs,
        "difficulty":       difficulty,
        "difficulty_probs": diff_probs,
        "concepts":         concepts,
        "summary":          summary,
        "flashcards":       fc_gen.to_dict_list(flashcards),
        "mcqs":             mcq_gen.to_dict_list(mcqs),
        "viva_questions":   viva_gen.to_dict_list(viva_qs),
        "study_plan":       plan_dict,
    }

    # ── Write to disk ──────────────────────────────────────────────────────
    safe_name = doc_name.replace(" ", "_").replace(".pdf", "")
    writer.write_summary(summary,                        safe_name)
    writer.write_flashcards(full_report["flashcards"],   safe_name)
    writer.write_mcqs(full_report["mcqs"],               safe_name)
    writer.write_viva(full_report["viva_questions"],     safe_name)
    writer.write_study_plan(plan_dict,                   safe_name)
    writer.write_report(full_report,                     safe_name)

    # ── Print summary to terminal ──────────────────────────────────────────
    _print_results(full_report)

    return full_report


def _print_results(report: dict) -> None:
    """Pretty-print the pipeline results to stdout."""
    sep = "=" * 60

    print(f"\n{sep}")
    print(f"  JARVIS 3.0 – Results for: {report['document']}")
    print(sep)
    print(f"  Words      : {report['word_count']}")
    print(f"  Sentences  : {report['num_sentences']}")
    print(f"  Subject    : {report['subject']}")
    print(f"  Difficulty : {report['difficulty']}")
    print(f"  Concepts   : {len(report['concepts'])}")
    print(f"\n{'─'*60}")
    print("  SUMMARY")
    print(f"{'─'*60}")
    print(f"  {report['summary']}")

    print(f"\n{'─'*60}")
    print(f"  KEY CONCEPTS ({len(report['concepts'])})")
    print(f"{'─'*60}")
    for i, c in enumerate(report["concepts"], 1):
        print(f"  {i:2d}. {c.title()}")

    print(f"\n{'─'*60}")
    print(f"  FLASHCARDS ({len(report['flashcards'])})")
    print(f"{'─'*60}")
    for fc in report["flashcards"][:5]:
        print(f"  ▶ {fc['front']}")
        print(f"    {fc['back'][:120]}…" if len(fc['back']) > 120 else f"    {fc['back']}")
        print()

    print(f"{'─'*60}")
    print(f"  MCQs ({len(report['mcqs'])})")
    print(f"{'─'*60}")
    for i, q in enumerate(report["mcqs"][:3], 1):
        print(f"  Q{i}. {q['question']}")
        for label, opt in q["options"].items():
            print(f"       {label}) {opt}")
        print(f"       ✓ {q['answer']}\n")

    print(f"{'─'*60}")
    print(f"  VIVA QUESTIONS ({len(report['viva_questions'])})")
    print(f"{'─'*60}")
    for i, q in enumerate(report["viva_questions"][:5], 1):
        print(f"  Q{i}. [{q['category']}] {q['question']}")

    sp = report["study_plan"]
    print(f"\n{'─'*60}")
    print(f"  STUDY PLAN  ({sp['total_days']} days / {sp['total_hours']} hrs)")
    print(f"{'─'*60}")
    for day in sp["days"][:3]:
        print(f"  Day {day['day_number']}  ({day['total_minutes']} min):")
        for s in day["sessions"]:
            print(f"    • [{s['duration_min']}m] {s['topic']}")

    print(f"\n{sep}")
    print("  All files saved to outputs/")
    print(sep)


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jarvis 3.0 – Deep Learning Powered Study Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pdf", action="append", dest="pdfs", metavar="FILE",
        help="Path to an academic PDF (can be repeated for multiple PDFs).",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run on a built-in sample text without needing a PDF.",
    )
    parser.add_argument(
        "--max-concepts", type=int, default=20,
        help="Maximum number of concepts to extract (default: 20).",
    )
    parser.add_argument(
        "--max-mcqs", type=int, default=15,
        help="Maximum number of MCQs to generate (default: 15).",
    )
    parser.add_argument(
        "--max-viva", type=int, default=20,
        help="Maximum number of viva questions (default: 20).",
    )
    parser.add_argument(
        "--max-cards", type=int, default=20,
        help="Maximum number of flashcards (default: 20).",
    )
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.demo:
        logger.info("Running in demo mode with built-in sample text.")
        run_pipeline(
            text=_DEMO_TEXT,
            doc_name="demo_mechanics_text",
            max_concepts=args.max_concepts,
            max_mcqs=args.max_mcqs,
            max_viva=args.max_viva,
            max_cards=args.max_cards,
        )
        return

    if not args.pdfs:
        print("Error: provide at least one --pdf <file> or use --demo")
        sys.exit(1)

    reader = PDFReader()
    for pdf_path in args.pdfs:
        try:
            raw_text = reader.read(pdf_path)
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Could not process '%s': %s", pdf_path, exc)
            continue

        run_pipeline(
            text=raw_text,
            doc_name=Path(pdf_path).name,
            max_concepts=args.max_concepts,
            max_mcqs=args.max_mcqs,
            max_viva=args.max_viva,
            max_cards=args.max_cards,
        )


if __name__ == "__main__":
    main()

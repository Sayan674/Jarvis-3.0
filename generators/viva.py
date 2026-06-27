"""
generators/viva.py
------------------
Generate viva (oral examination) questions from extracted concepts and the
document's subject classification.

Question types produced:
  - Definition questions   ("What is <concept>?")
  - Explanation questions  ("Explain the role of <concept>.")
  - Comparison questions   ("Compare <A> and <B>.")
  - Application questions  ("How is <concept> applied in real-world scenarios?")
  - Analysis questions     ("Analyse the significance of <concept>.")
"""

import logging
import random
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class VivaQuestion:
    """A single viva question with its category and source concept."""
    question:  str
    category:  str
    concept:   str


class VivaQuestionGenerator:
    """
    Generates a diverse set of viva questions.

    Parameters
    ----------
    seed : int  – random seed for reproducibility.
    """

    _DEFINITION_TEMPLATES = [
        "What is {concept}?",
        "Define {concept} in the context of this topic.",
        "What do you understand by the term '{concept}'?",
        "Give a precise definition of {concept}.",
    ]

    _EXPLANATION_TEMPLATES = [
        "Explain the role of {concept} in detail.",
        "How does {concept} work? Provide a step-by-step explanation.",
        "Why is {concept} important in this subject?",
        "Describe the significance of {concept}.",
    ]

    _COMPARISON_TEMPLATES = [
        "Compare and contrast {concept_a} and {concept_b}.",
        "What are the key differences between {concept_a} and {concept_b}?",
        "How does {concept_a} differ from {concept_b}?",
    ]

    _APPLICATION_TEMPLATES = [
        "How is {concept} applied in practical scenarios?",
        "Give a real-world example where {concept} is used.",
        "Describe an application of {concept} in engineering or science.",
    ]

    _ANALYSIS_TEMPLATES = [
        "Analyse the advantages and disadvantages of {concept}.",
        "Critically evaluate the concept of {concept}.",
        "What are the limitations of {concept}?",
    ]

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def generate(
        self,
        concepts: list[str],
        subject: str = "",
        max_questions: int = 20,
    ) -> list[VivaQuestion]:
        """
        Parameters
        ----------
        concepts      : list[str]
        subject       : str       – classified subject (for context in templates).
        max_questions : int

        Returns
        -------
        questions : list[VivaQuestion]
        """
        if not concepts:
            logger.warning("VivaQuestionGenerator: no concepts provided")
            return []

        questions: list[VivaQuestion] = []
        titled    = [c.title() for c in concepts]

        for concept in titled[:max_questions]:
            q_type = self._rng.choice(
                ["definition", "explanation", "application", "analysis"]
            )

            if q_type == "definition":
                tmpl = self._rng.choice(self._DEFINITION_TEMPLATES)
                q    = tmpl.format(concept=concept)
                cat  = "Definition"
            elif q_type == "explanation":
                tmpl = self._rng.choice(self._EXPLANATION_TEMPLATES)
                q    = tmpl.format(concept=concept)
                cat  = "Explanation"
            elif q_type == "application":
                tmpl = self._rng.choice(self._APPLICATION_TEMPLATES)
                q    = tmpl.format(concept=concept)
                cat  = "Application"
            else:
                tmpl = self._rng.choice(self._ANALYSIS_TEMPLATES)
                q    = tmpl.format(concept=concept)
                cat  = "Analysis"

            questions.append(VivaQuestion(question=q, category=cat, concept=concept))

        # Add some comparison questions if we have enough concepts
        if len(titled) >= 2:
            for _ in range(min(5, max_questions - len(questions))):
                a, b = self._rng.sample(titled, 2)
                tmpl = self._rng.choice(self._COMPARISON_TEMPLATES)
                q    = tmpl.format(concept_a=a, concept_b=b)
                questions.append(
                    VivaQuestion(question=q, category="Comparison", concept=f"{a} vs {b}")
                )

        logger.info("Viva questions generated: %d", len(questions))
        return questions

    def to_dict_list(self, questions: list[VivaQuestion]) -> list[dict]:
        return [
            {"question": q.question, "category": q.category, "concept": q.concept}
            for q in questions
        ]

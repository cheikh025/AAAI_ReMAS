import logging
import os
import re
from typing import Any, List, Optional

from .benchmark import Benchmark

logger = logging.getLogger(__name__)

# Answer index to letter mapping
INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
LETTER_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3}

# All 57 MMLU subjects
MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing", "medical_genetics",
    "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]


def _format_choices(choices: List[str]) -> str:
    parts = []
    for i, choice in enumerate(choices):
        letter = INDEX_TO_LETTER[i]
        parts.append(f"{letter}) {choice}")
    return "\n".join(parts)


class MMLU(Benchmark):
    """Benchmark class for the MMLU (Massive Multitask Language Understanding) dataset.

    MMLU covers 57 subjects across STEM, humanities, social sciences, and
    professional domains.  Each example is a 4-way multiple-choice question.

    Example structure after loading:
    {
        "id": "abstract_algebra-test-0",
        "question": "Find the degree ...",
        "subject": "abstract_algebra",
        "choices": ["2", "3", "6", "12"],
        "answer": 3,           # integer index 0-3
        "answer_letter": "D",  # corresponding letter
        "formatted_choices": "A) 2\nB) 3\nC) 6\nD) 12"
    }
    """

    def __init__(self, path: str = None, mode: str = "all", **kwargs):
        path = os.path.expanduser(path or "~/.ReMAS/data/mmlu")
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)

    def _load_data(self):
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("The 'datasets' package is required for MMLU. Install it with: pip install datasets")

        cache_dir = os.path.join(self.path, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        logger.info("Loading MMLU dataset from HuggingFace (cais/mmlu, config='all') ...")
        ds = load_dataset("cais/mmlu", "all", cache_dir=cache_dir)

        if self.mode == "train" or self.mode == "all":
            self._dev_data = self._convert_split(ds.get("dev"), "dev")
        if self.mode == "dev" or self.mode == "all":
            self._dev_data = self._convert_split(ds.get("validation"), "validation")
        if self.mode == "test" or self.mode == "all":
            self._test_data = self._convert_split(ds.get("test"), "test")

        test_n = len(self._test_data) if self._test_data else 0
        dev_n = len(self._dev_data) if self._dev_data else 0
        train_n = len(self._train_data) if self._train_data else 0
        logger.info(f"MMLU loaded: {train_n} train, {dev_n} dev, {test_n} test examples")

    def _convert_split(self, split, split_name: str) -> Optional[List[dict]]:
        if split is None:
            return None
        data = []
        for i, row in enumerate(split):
            answer_idx = row["answer"]
            choices = list(row["choices"])
            data.append({
                "id": f"{row['subject']}-{split_name}-{i}",
                "question": row["question"],
                "subject": row["subject"],
                "choices": choices,
                "answer": answer_idx,
                "answer_letter": INDEX_TO_LETTER[answer_idx],
                "formatted_choices": _format_choices(choices),
            })
        return data

    def _get_id(self, example: Any) -> Any:
        return example["id"]

    def _get_label(self, example: Any) -> Any:
        return example["answer_letter"]

    def get_input_keys(self):
        return ["question", "formatted_choices"]

    def get_output_keys(self):
        return ["answer"]

    @staticmethod
    def extract_answer_letter(text: str) -> Optional[str]:
        if not text:
            return None
        text = text.strip()
        match = re.search(r"(?:answer|Answer|ANSWER)\s*(?:is|:)\s*\(?([A-Da-d])\)?", text)
        if match:
            return match.group(1).upper()
        match = re.search(r"\\boxed\{([A-Da-d])\}", text)
        if match:
            return match.group(1).upper()
        match = re.search(r"\b([A-Da-d])\s*[.)]*\s*$", text)
        if match:
            return match.group(1).upper()
        match = re.search(r"\b([A-Da-d])\b", text)
        if match:
            return match.group(1).upper()
        return None

    def evaluate(self, prediction: Any, label: Any) -> dict:
        predicted_letter = self.extract_answer_letter(str(prediction))
        correct = 1.0 if predicted_letter == label else 0.0
        logger.debug(f"MMLU eval: predicted={predicted_letter} | expected={label} | correct={correct}")
        return {"accuracy": correct}

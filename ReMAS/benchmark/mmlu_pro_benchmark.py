import json
import logging
import os
import random
import re
from typing import Any, List, Optional

from .benchmark import Benchmark

logger = logging.getLogger(__name__)

# Answer index to letter mapping (10 choices: A-J)
INDEX_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
                   5: "F", 6: "G", 7: "H", 8: "I", 9: "J"}
LETTER_TO_INDEX = {v: k for k, v in INDEX_TO_LETTER.items()}

# All 14 MMLU-Pro categories
MMLU_PRO_CATEGORIES = [
    "math", "physics", "chemistry", "law", "engineering",
    "other", "economics", "health", "psychology", "business",
    "biology", "philosophy", "computer science", "history",
]


def _format_choices(options: List[str]) -> str:
    parts = []
    for i, option in enumerate(options):
        letter = INDEX_TO_LETTER[i]
        parts.append(f"{letter}) {option}")
    return "\n".join(parts)


class MMLUPro(Benchmark):
    """Benchmark class for MMLU-Pro (TIGER-Lab/MMLU-Pro).

    MMLU-Pro covers 14 broad categories with 10-way multiple-choice questions.

    Example structure after loading:
    {
        "id": "math-test-0",
        "question": "Find the characteristic of the ring 2Z.",
        "category": "math",
        "choices": ["0", "30", "3", "10", "12", "50", "2", "100", "20", "5"],
        "answer_index": 0,
        "answer_letter": "A",
        "formatted_choices": "A) 0\nB) 30\nC) 3\n...",
        "cot_content": "A: Let's think step by step..."
    }
    """

    def __init__(self, path: str = None, mode: str = "all", **kwargs):
        path = os.path.expanduser(path or "~/.ReMAS/data/mmlu_pro")
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)

    def _load_data(self):
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("The 'datasets' package is required. Install it with: pip install datasets")

        cache_dir = os.path.join(self.path, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        logger.info("Loading MMLU-Pro dataset from HuggingFace (TIGER-Lab/MMLU-Pro) ...")
        ds = load_dataset("TIGER-Lab/MMLU-Pro", cache_dir=cache_dir)

        if self.mode in ("dev", "all"):
            self._dev_data = self._convert_split(ds.get("validation"), "validation")
        if self.mode in ("test", "all"):
            self._test_data = self._convert_split(ds.get("test"), "test")

        test_n = len(self._test_data) if self._test_data else 0
        dev_n = len(self._dev_data) if self._dev_data else 0
        logger.info(f"MMLU-Pro loaded: {dev_n} validation, {test_n} test examples")

    def _convert_split(self, split, split_name: str) -> Optional[List[dict]]:
        if split is None:
            return None
        data = []
        for i, row in enumerate(split):
            answer_letter = str(row["answer"]).upper()
            answer_idx = LETTER_TO_INDEX.get(answer_letter, 0)
            options = list(row["options"])
            data.append({
                "id": f"{row['category']}-{split_name}-{i}",
                "question": row["question"],
                "category": row["category"],
                "choices": options,
                "answer_index": answer_idx,
                "answer_letter": answer_letter,
                "formatted_choices": _format_choices(options),
                "cot_content": row.get("cot_content", ""),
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

    _LETTERS = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"}

    @staticmethod
    def extract_answer(text: str) -> Optional[str]:
        return MMLUPro.extract_answer_letter(text)

    @staticmethod
    def extract_answer_letter(text: str) -> Optional[str]:
        if not text:
            return None
        text = text.strip()
        try:
            obj = json.loads(text)
            for key in ("response", "answer", "Answer", "choice"):
                val = str(obj.get(key, "")).strip().upper()
                if len(val) == 1 and val in MMLUPro._LETTERS:
                    return val
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
        match = re.search(r"answer is \(?([A-J])\)?", text)
        if match:
            return match.group(1)
        match = re.search(r'.*[aA]nswer:\s*([A-J])', text)
        if match:
            return match.group(1)
        match = re.search(r'[oO]ption\s+([A-J])\b', text)
        if match:
            return match.group(1)
        for line in reversed(text.splitlines()):
            stripped = line.strip().strip('()."\'')
            if len(stripped) == 1 and stripped.upper() in MMLUPro._LETTERS:
                return stripped.upper()
        match = re.search(r'\\boxed\{([A-J])\}', text)
        if match:
            return match.group(1)
        match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
        if match:
            return match.group(0)
        return None

    def evaluate(self, prediction: Any, label: Any) -> dict:
        predicted_letter = self.extract_answer_letter(str(prediction))
        correct = 1.0 if (predicted_letter is not None and predicted_letter == label) else 0.0
        #logger.debug(f"MMLU-Pro eval: predicted={predicted_letter} | expected={label} | correct={correct}")
        return {"accuracy": correct}

    def format_example_for_grounding(self, example: dict) -> str:
        lines = []
        for key in self.get_input_keys():
            if key in example:
                lines.append(f"  {key}: {example[key]}")
        
        if example.get("cot_content"):
            lines.append(f"  GROUND TRUTH REASONING: {example['cot_content']}")
        
        lines.append(f"  GROUND TRUTH FINAL ANSWER: {self.get_label(example)}")
        return "\n".join(lines)

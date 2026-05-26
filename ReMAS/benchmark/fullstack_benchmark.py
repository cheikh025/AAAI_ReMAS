import asyncio
import logging
import os
import requests
from typing import Any, Dict, List, Optional
from datasets import load_dataset

from .benchmark import Benchmark

logger = logging.getLogger(__name__)


class FullStackBench(Benchmark):
    """Benchmark class for evaluating code generation on the FullStackBench dataset."""

    def __init__(self, path: str = None, mode: str = "test", locale: str = "en",
                 sandbox_endpoint: str = None, compile_timeout: int = 120,
                 run_timeout: int = 120, **kwargs):
        self.locale = locale
        self.sandbox_endpoint = sandbox_endpoint or os.environ.get(
            "SANDBOX_FUSION_ENDPOINT", "http://localhost:8080"
        )
        self.compile_timeout = compile_timeout
        self.run_timeout = run_timeout
        self.dataset_name = f"full_stack_bench_{locale}"
        self._raw_data: Optional[List[Dict]] = None

        path = os.path.expanduser(path or f"~/.ReMAS/data/fullstack_{locale}")
        super().__init__(name=type(self).__name__, path=path, mode=mode, **kwargs)

    def _load_data(self):
        logger.info(f"Loading FullStackBench ({self.locale}) from Hugging Face...")
        try:
            dataset = load_dataset("ByteDance/FullStackBench", self.locale, split="test")
            self._raw_data = list(dataset)
            logger.info(f"Loaded {len(self._raw_data)} examples from FullStackBench (test split)")
            if self.mode in ["test", "all"]:
                self._test_data = self._raw_data
            else:
                logger.warning(f"FullStackBench only has 'test' split. Mode '{self.mode}' is not available.")
                self._test_data = []
            self._train_data = None
            self._dev_data = None
        except Exception as e:
            logger.error(f"Failed to load FullStackBench: {e}")
            raise

    def _get_label(self, example: Any) -> Any:
        return example

    def _get_id(self, example: Any) -> Any:
        return example["id"]

    def get_input_keys(self) -> List[str]:
        return ["content"]

    def get_output_keys(self) -> List[str]:
        return ["code"]

    def evaluate(self, prediction: Any, label: Any) -> dict:
        if "```" not in str(prediction):
            lang = label.get("labels", {}).get("programming_language", "python")
            prediction = f"``` {lang}\n{prediction}\n```"
        example = label
        config = {
            "dataset_type": "AutoEvalDataset",
            "compile_timeout": self.compile_timeout,
            "run_timeout": self.run_timeout,
            "provided_data": example,
        }
        try:
            response = requests.post(
                f"{self.sandbox_endpoint}/submit",
                json={"dataset": self.dataset_name, "id": example["id"],
                      "completion": prediction, "config": config},
                timeout=self.compile_timeout + self.run_timeout + 10,
            )
            response.raise_for_status()
            result = response.json()
            accepted = result.get("accepted", False)
            tests = result.get("tests", [])
            if tests:
                passed = sum(1 for t in tests if t.get("passed", False))
                pass_rate = passed / len(tests)
            else:
                pass_rate = 1.0 if accepted else 0.0
            return {"pass_rate": pass_rate, "accepted": accepted, "tests": tests,
                    "error": result.get("error", None)}
        except requests.exceptions.RequestException as e:
            logger.error(f"SandboxFusion request failed: {e}")
            return {"pass_rate": 0.0, "accepted": False, "tests": [],
                    "error": f"SandboxFusion request failed: {str(e)}"}
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return {"pass_rate": 0.0, "accepted": False, "tests": [],
                    "error": f"Evaluation error: {str(e)}"}

    async def async_evaluate(self, prediction: Any, label: Any) -> dict:
        return await asyncio.to_thread(self.evaluate, prediction, label)

    def get_prompts(self, indices: Optional[List[int]] = None) -> List[Dict]:
        data = self._test_data if self._test_data else []
        if indices:
            data = [data[i] for i in indices if i < len(data)]
        config = {"dataset_type": "AutoEvalDataset", "language": label.get("labels", {}).get("programming_language", "python"), "compile_timeout": self.compile_timeout,
                  "run_timeout": self.run_timeout, "provided_data": data}
        try:
            response = requests.post(
                f"{self.sandbox_endpoint}/get_prompts",
                json={"dataset": self.dataset_name, "config": config},
                timeout=30,
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to get prompts from SandboxFusion: {e}")
            return [{"id": item["id"], "prompt": item["content"],
                     "labels": item.get("labels", {})} for item in data]

    def get_categories(self) -> List[str]:
        if not self._test_data:
            return []
        return sorted({item["labels"]["category"] for item in self._test_data
                       if "labels" in item and "category" in item["labels"]})

    def get_languages(self) -> List[str]:
        if not self._test_data:
            return []
        return sorted({item["labels"]["programming_language"] for item in self._test_data
                       if "labels" in item and "programming_language" in item["labels"]})

    def get_difficulties(self) -> List[str]:
        if not self._test_data:
            return []
        return sorted({item["labels"]["difficulty"] for item in self._test_data
                       if "labels" in item and "difficulty" in item["labels"]})

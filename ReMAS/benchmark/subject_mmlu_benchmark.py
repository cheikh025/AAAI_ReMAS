import logging
from typing import List, Optional

from .mmlu_benchmark import MMLU

logger = logging.getLogger(__name__)


class SubjectMMLUBenchmark(MMLU):
    """MMLU benchmark filtered by subject."""

    def __init__(self, subject: Optional[str] = None, path: str = None, mode: str = "all", **kwargs):
        self.subject_filter = subject
        super().__init__(path=path, mode=mode, **kwargs)
        if subject:
            self.name = f"{self.name}_{subject}"

    def _filter_data(self, data: List[dict]) -> Optional[List[dict]]:
        if not data:
            return None
        filtered = [ex for ex in data if ex.get("subject") == self.subject_filter]
        return filtered if filtered else None

    def _load_data(self):
        super()._load_data()
        if self.subject_filter:
            self._train_data = self._filter_data(self._train_data)
            self._dev_data   = self._filter_data(self._dev_data)
            self._test_data  = self._filter_data(self._test_data)
            test_n = len(self._test_data) if self._test_data else 0
            dev_n  = len(self._dev_data)  if self._dev_data  else 0
            logger.info(f"Filtered MMLU to subject='{self.subject_filter}': {dev_n} dev, {test_n} test examples")

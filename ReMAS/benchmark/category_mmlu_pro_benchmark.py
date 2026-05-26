import logging
from typing import List, Optional

from .mmlu_pro_benchmark import MMLUPro

logger = logging.getLogger(__name__)


class CategoryMMLUProBenchmark(MMLUPro):
    """MMLU-Pro benchmark filtered by category."""

    def __init__(self, category: Optional[str] = None, path: str = None, mode: str = "all", **kwargs):
        self.category_filter = category
        super().__init__(path=path, mode=mode, **kwargs)
        if category:
            self.name = f"{self.name}_{category}"

    def _filter_data(self, data: List[dict]) -> Optional[List[dict]]:
        if not data:
            return None
        filtered = [ex for ex in data if ex.get("category") == self.category_filter]
        return filtered if filtered else None

    def _load_data(self):
        super()._load_data()
        if self.category_filter:
            self._train_data = self._filter_data(self._train_data)
            self._dev_data   = self._filter_data(self._dev_data)
            self._test_data  = self._filter_data(self._test_data)
            test_n = len(self._test_data) if self._test_data else 0
            dev_n  = len(self._dev_data)  if self._dev_data  else 0
            logger.info(f"Filtered MMLU-Pro to category='{self.category_filter}': {dev_n} validation, {test_n} test examples")

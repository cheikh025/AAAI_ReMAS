import logging
from typing import List, Optional

from .math_benchmark import MATH

logger = logging.getLogger(__name__)


class SubjectMATHBenchmark(MATH):
    """MATH benchmark filtered by subject and/or difficulty level."""

    def __init__(self, subject: Optional[str] = None, level: Optional[str] = None,
                 path: str = None, mode: str = "all", **kwargs):
        self.subject = subject
        self.level = level
        filters = []
        if subject:
            filters.append(f"subj_{subject.replace(' ', '_')}")
        if level:
            filters.append(f"lvl_{level.replace(' ', '_')}")
        self.filter_name = "_".join(filters) if filters else "unfiltered"
        super().__init__(path=path, mode=mode, **kwargs)
        self.name = f"{self.name}_{self.filter_name}"

    def _filter_data(self, data: List[dict]) -> List[dict]:
        if not data:
            return None
        filtered = []
        for item in data:
            if self.subject and item.get("type", "") != self.subject:
                continue
            if self.level and item.get("level", "") != self.level:
                continue
            filtered.append(item)
        return filtered

    def _load_data(self):
        super()._load_data()
        if any([self.subject, self.level]):
            self._train_data = self._filter_data(self._train_data)
            self._test_data  = self._filter_data(self._test_data)
            train_count = len(self._train_data) if self._train_data else 0
            test_count  = len(self._test_data)  if self._test_data  else 0
            logger.info(f"Filtered MATH benchmark: {train_count} train, {test_count} test examples "
                        f"(subject={self.subject}, level={self.level})")

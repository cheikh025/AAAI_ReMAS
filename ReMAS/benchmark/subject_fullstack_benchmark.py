import logging
import random
from typing import List, Optional

from .fullstack_benchmark import FullStackBench

logger = logging.getLogger(__name__)


class SubjectFullStackBench(FullStackBench):
    """FullStackBench filtered by language, category, and/or difficulty.

    When n_hard and n_medium are set, _load_data() pre-selects exactly that many
    hard and medium examples using build_seed, so the optimizer's rng.sample()
    receives a fixed stratified pool identical across all three benchmarks.
    """

    def __init__(self, language: Optional[str] = None, category: Optional[str] = None,
                 difficulty: Optional[str] = None, path: str = None, mode: str = "test",
                 locale: str = "en", sandbox_endpoint: str = None,
                 compile_timeout: int = 120, run_timeout: int = 120,
                 n_hard: Optional[int] = None, n_medium: Optional[int] = None,
                 build_seed: int = 42, **kwargs):
        self.language = language
        self.category = category
        self.difficulty = difficulty
        self.n_hard = n_hard
        self.n_medium = n_medium
        self.build_seed = build_seed
        filters = []
        if language:
            filters.append(f"lang_{language}")
        if category:
            filters.append(f"cat_{category.replace(' ', '_')}")
        if difficulty:
            filters.append(f"diff_{difficulty}")
        self.filter_name = "_".join(filters) if filters else "unfiltered"
        super().__init__(path=path, mode=mode, locale=locale, sandbox_endpoint=sandbox_endpoint,
                         compile_timeout=compile_timeout, run_timeout=run_timeout, **kwargs)
        self.name = f"{self.name}_{self.filter_name}"

    def _filter_data(self, data: List[dict]) -> List[dict]:
        if not data:
            return None
        filtered = []
        for item in data:
            labels = item.get("labels", {})
            if self.language and labels.get("programming_language", "") != self.language:
                continue
            if self.category and labels.get("category", "") != self.category:
                continue
            if self.difficulty and labels.get("difficulty", "") != self.difficulty:
                continue
            filtered.append(item)
        return filtered

    def _load_data(self):
        super()._load_data()
        if any([self.language, self.category, self.difficulty]):
            self._test_data = self._filter_data(self._test_data)
            test_count = len(self._test_data) if self._test_data else 0
            logger.info(f"Filtered FullStackBench: {test_count} examples "
                        f"(language={self.language}, category={self.category}, "
                        f"difficulty={self.difficulty})")

        if self.n_hard is not None and self.n_medium is not None and self._test_data:
            rng = random.Random(self.build_seed)
            hard   = [ex for ex in self._test_data if ex.get("labels", {}).get("difficulty") == "hard"]
            medium = [ex for ex in self._test_data if ex.get("labels", {}).get("difficulty") == "medium"]
            selected = (
                rng.sample(hard,   min(self.n_hard,   len(hard))) +
                rng.sample(medium, min(self.n_medium, len(medium)))
            )
            self._test_data = selected
            logger.info(f"Stratified search pool: {len(selected)} examples "
                        f"({min(self.n_hard, len(hard))}h + {min(self.n_medium, len(medium))}m)")

from __future__ import annotations

import unittest
from unittest import mock

from ReMAS.core.llm import LLMConfig
from scripts import experiment_mind2web


class ExperimentMind2WebTests(unittest.TestCase):
    def test_mind2web_openrouter_routing_is_deepseek_only_without_reasoning(self) -> None:
        args = type("Args", (), {"llm_backend": "openrouter"})()
        configs = [
            LLMConfig(
                model="deepseek/deepseek-v4-flash",
                provider={"order": ["alibaba", "deepseek"]},
                reasoning={"effort": "high"},
            )
            for _ in range(3)
        ]

        experiment_mind2web.apply_mind2web_llm_routing(args, *configs)

        for config in configs:
            self.assertEqual(config.provider, {
                "only": ["deepseek"],
                "allow_fallbacks": False,
            })
            self.assertEqual(config.reasoning, {"effort": "none"})

    def test_full_dataset_is_used_for_every_domain_benchmark(self) -> None:
        constructions: list[dict] = []
        requested_modes: list[str] = []

        class FakeDomainBenchmark:
            def __init__(self, **kwargs) -> None:
                constructions.append(kwargs)

            def get_data_by_mode(self, mode: str) -> list[dict]:
                requested_modes.append(mode)
                return [{"id": index} for index in range(20)]

        with mock.patch.object(
            experiment_mind2web,
            "DomainMind2WebBenchmark",
            FakeDomainBenchmark,
        ):
            scenarios = experiment_mind2web.build_scenarios(
                top_k=20,
                data_dir="/tmp/mind2web",
                required_tasks=20,
            )

        self.assertEqual(
            [scenario["id"] for scenario in scenarios],
            ["travel", "shopping", "entertainment"],
        )
        self.assertEqual(requested_modes, ["test", "test", "test"])
        self.assertEqual(len(constructions), 3)
        self.assertEqual(
            [construction["domain"] for construction in constructions],
            ["Travel", "Shopping", "Entertainment"],
        )
        self.assertTrue(
            all(construction["path"] == "/tmp/mind2web" for construction in constructions)
        )


if __name__ == "__main__":
    unittest.main()

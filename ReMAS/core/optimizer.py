from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import dspy

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.compile.compiler import TopologyCompiler
from ReMAS.compile.scenario_describer import ScenarioDescriber
from ReMAS.compile.selector import CompilationSelector
from ReMAS.core.llm import LLMConfig
from ReMAS.core.persistence import PersistenceManager
from ReMAS.core.population import Member, Population
from ReMAS.evaluate.prompt_optimizer import PromptOptimizer
from ReMAS.evaluate.runner import WorkflowRunner
from ReMAS.search.mutator import TopologyMutator
from ReMAS.search.seeder import TopologySeeder


@dataclass
class RunResult:
    best_member: Member
    generation_reached: int


class RobustOptimizer:
    """
    Full evolutionary topology search.

    topology_llm  : LLMConfig  - used by seeder and mutator (high temperature, structural diversity)
    compiler_llm  : LLMConfig  - used by compiler, scenario describer, and prompt proposal (low temperature, precise)
    executor_lm_kwargs : dict[str, Any] - kwargs used to construct DSPy LMs for evaluation
    """

    def __init__(
        self,
        topology_llm: LLMConfig,
        compiler_llm: LLMConfig,
        executor_lm_kwargs: dict[str, Any],
        benchmark: Benchmark,
        scenarios: list[dict],
        task_description: str,
        output_dir: Path,
        initial_population_size: int = 8,
        max_topology_nodes: int = 5,
        compilations_per_scenario: int = 3,
        generation_limit: int = 10,
        fitness_threshold: float = 1.0,
        final_eval_examples: int = 20,
        seed: int = 42,
        mutations_per_generation: int = 1,
        token_budget: float = 4000.0,
        token_penalty_lambda: float = 0.25,
        enable_prompt_optimization: bool = True,
        enable_scenario_grounding: bool = True,
        api_concurrency: int = 32,
    ) -> None:
        executor_lm_kwargs = dict(executor_lm_kwargs)
        executor_lm_kwargs["cache"] = False
        _executor_provider = executor_lm_kwargs.pop("provider", None)
        _executor_reasoning = executor_lm_kwargs.pop("reasoning", None)
        _extra: dict[str, Any] = {}
        if _executor_provider is not None:
            _extra["provider"] = _executor_provider
        if _executor_reasoning is not None:
            _extra["reasoning"] = _executor_reasoning
        if _extra:
            executor_lm_kwargs["extra_body"] = _extra
        self._scenarios = scenarios
        self._task_description = task_description
        self._generation_limit = generation_limit
        self._fitness_threshold = fitness_threshold
        self._benchmark = benchmark
        self._final_eval_examples = final_eval_examples
        self._mutations_per_generation = mutations_per_generation
        self._token_budget = token_budget
        self._token_penalty_lambda = token_penalty_lambda
        self._enable_prompt_optimization = enable_prompt_optimization
        self._seed = seed
        self._initial_population_size = initial_population_size
        self._max_topology_nodes = max_topology_nodes
        self._compilations_per_scenario = compilations_per_scenario
        self._topology_llm = topology_llm
        self._compiler_llm = compiler_llm
        self._executor_model = str(executor_lm_kwargs.get("model", ""))
        self._rng = random.Random(seed)
        self._persistence = PersistenceManager(output_dir=output_dir, scenarios=scenarios)

        if api_concurrency < 1:
            raise ValueError("api_concurrency must be at least 1.")
        self._api_concurrency = api_concurrency
        self._api_sem = asyncio.Semaphore(api_concurrency)

        self._seeder = TopologySeeder(config=topology_llm, api_sem=self._api_sem)
        self._mutator = TopologyMutator(config=topology_llm, api_sem=self._api_sem)
        self._describer = (
            ScenarioDescriber(config=compiler_llm, api_sem=self._api_sem)
            if enable_scenario_grounding
            else None
        )
        compiler = TopologyCompiler(config=compiler_llm, api_sem=self._api_sem)
        runner = WorkflowRunner(lm_kwargs=executor_lm_kwargs, api_sem=self._api_sem)
        prompt_lm_kwargs: dict[str, Any] = {
            "model": compiler_llm.model,
            "api_key": compiler_llm.api_key,
            "base_url": compiler_llm.base_url,
            "temperature": compiler_llm.temperature,
            "num_retries": compiler_llm.max_retries,
            "cache": False,
        }
        if compiler_llm.provider is not None:
            prompt_lm_kwargs["extra_body"] = {"provider": compiler_llm.provider}
        prompt_lm = dspy.LM(**prompt_lm_kwargs)
        task_lm = dspy.LM(**executor_lm_kwargs)
        self._prompt_optimizer = PromptOptimizer(
            prompt_lm=prompt_lm,
            task_lm=task_lm,
            enabled=enable_prompt_optimization,
        )

        self._selector = CompilationSelector(
            compiler=compiler,
            runner=runner,
            optimizer=self._prompt_optimizer,
            benchmark=benchmark,
            compilations_per_scenario=compilations_per_scenario,
        )
        self._population = Population(max_size=initial_population_size * 2)

    def _member(
        self,
        topology,
        *,
        generation: int,
        parent_id: str | None = None,
        created_by: Literal["seed", "mutate", "crossover"] = "seed",
    ) -> Member:
        return Member(
            topology=topology,
            generation=generation,
            parent_id=parent_id,
            created_by=created_by,
            token_budget=self._token_budget,
            token_penalty_lambda=self._token_penalty_lambda,
        )

    async def _compile_member(
        self,
        member: Member,
        eval_data: dict[str, list[dict]],
        parent_member: Member | None = None,
    ) -> None:
        member_dir = self._persistence.member_dir(member)

        async def _compile_scenario(scenario: dict) -> None:
            sid = scenario["id"]
            compiled, score = await self._selector.select(
                member.topology,
                scenario,
                member_dir,
                eval_data=eval_data[sid],
                parent_member=parent_member,
            )
            member.compiled[sid] = compiled
            member.scores[sid] = score
            self._persistence.save_member(member)

        await asyncio.gather(*[_compile_scenario(s) for s in self._scenarios])

    async def run(self) -> RunResult:
        import datetime

        try:
            self._persistence.initialize_run()

            self._persistence.save_config(
                {
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "topology_model": self._topology_llm.model,
                    "topology_temperature": self._topology_llm.temperature,
                    "compiler_model": self._compiler_llm.model,
                    "compiler_temperature": self._compiler_llm.temperature,
                    "executor_model": self._executor_model,
                    "task_description": self._task_description,
                    "scenarios": [s["id"] for s in self._scenarios],
                    "initial_population_size": self._initial_population_size,
                    "max_topology_nodes": self._max_topology_nodes,
                    "compilations_per_scenario": self._compilations_per_scenario,
                    "generation_limit": self._generation_limit,
                    "final_eval_examples": self._final_eval_examples,
                    "seed": self._seed,
                    "mutations_per_generation": self._mutations_per_generation,
                    "fitness_threshold": self._fitness_threshold,
                    "token_budget": self._token_budget,
                    "token_penalty_lambda": self._token_penalty_lambda,
                    "prompt_optimization_enabled": self._enable_prompt_optimization,
                    "api_concurrency": self._api_concurrency,
                },
            )

            eval_data: dict[str, list[dict]] = {}
            for scenario in self._scenarios:
                sid = scenario["id"]
                bench = scenario.get("benchmark") or self._benchmark
                pool = bench.get_data_by_mode(mode="test")
                eval_data[sid] = self._rng.sample(
                    pool,
                    min(self._final_eval_examples, len(pool)),
                )
            self._persistence.save_eval_data(eval_data)

            if self._describer is not None:
                descriptions = await asyncio.gather(
                    *[
                        self._describer.describe(
                            (s.get("benchmark") or self._benchmark),
                            base_description=s.get("description", ""),
                            scenario_id=s.get("id", ""),
                            input_fields=s.get("input_fields", ""),
                            output_fields=s.get("output_fields", ""),
                            examples=eval_data[s["id"]],
                        )
                        for s in self._scenarios
                    ]
                )
                for scenario, description in zip(self._scenarios, descriptions):
                    scenario["description"] = description
                self._persistence.save_scenario_descriptions(self._scenarios)

            topologies = await self._seeder.seed(
                self._task_description,
                n=self._population.max_size // 2,
                max_nodes=self._max_topology_nodes,
            )
            self._persistence.save_seeder_output(topologies)

            seed_members = [
                self._member(topology=topology, generation=0)
                for topology in topologies
            ]
            for member in seed_members:
                self._persistence.save_member(member)

            await asyncio.gather(
                *[self._compile_member(member, eval_data) for member in seed_members]
            )
            for member in seed_members:
                self._population.add(member)
            self._persistence.save_generation(generation=0, population=self._population)

            generation = 1
            while generation <= self._generation_limit:
                best = self._population.best
                if best and best.fitness is not None and best.fitness >= self._fitness_threshold:
                    break

                parents = self._population.select_parents(self._mutations_per_generation)
                if not parents:
                    break

                explored = [
                    (m.topology.topology, m.fitness)
                    for m in self._population.members
                ]
                child_topologies = await asyncio.gather(
                    *[
                        self._mutator.mutate(
                            parent,
                            generation,
                            max_nodes=self._max_topology_nodes,
                            explored=explored,
                        )
                        for parent in parents
                    ]
                )
                children = [
                    self._member(
                        topology=topology,
                        generation=generation,
                        parent_id=parent.id,
                        created_by="mutate",
                    )
                    for parent, topology in zip(parents, child_topologies)
                ]
                for child in children:
                    self._persistence.save_member(child)

                await asyncio.gather(
                    *[
                        self._compile_member(child, eval_data, parent_member=parent)
                        for child, parent in zip(children, parents)
                    ]
                )
                self._population.next_generation(children)
                self._persistence.save_generation(generation, self._population)

                generation += 1

            best_member = self._population.best
            if best_member is None:
                raise RuntimeError("No evaluated members were produced.")

            generation_reached = generation - 1
            self._persistence.save_final_results(generation_reached, self._population)

            seeder_tok   = self._seeder.total_tokens()
            mutator_tok  = self._mutator.total_tokens()
            compiler_tok = self._selector.total_tokens()

            exec_prompt = exec_completion = 0
            for member in self._population.members:
                for score in member.scores.values():
                    n = score.n_examples
                    exec_prompt     += round(score.avg_tokens.prompt     * n)
                    exec_completion += round(score.avg_tokens.completion * n)
            executor_tok = {
                "prompt_tokens":     exec_prompt,
                "completion_tokens": exec_completion,
                "total":             exec_prompt + exec_completion,
                "note": "final eval only; compilation-selection evals excluded",
            }

            total_tok = {
                "prompt_tokens":     seeder_tok["prompt_tokens"]     + mutator_tok["prompt_tokens"]     + compiler_tok["prompt_tokens"]     + exec_prompt,
                "completion_tokens": seeder_tok["completion_tokens"] + mutator_tok["completion_tokens"] + compiler_tok["completion_tokens"] + exec_completion,
                "total":             seeder_tok["total"]             + mutator_tok["total"]             + compiler_tok["total"]             + executor_tok["total"],
            }
            self._persistence.save_token_usage({
                "seeder":    seeder_tok,
                "mutator":   mutator_tok,
                "compiler":  compiler_tok,
                "execution": executor_tok,
                "total":     total_tok,
            })

            return RunResult(
                best_member=best_member,
                generation_reached=generation_reached,
            )
        finally:
            self._prompt_optimizer.close()

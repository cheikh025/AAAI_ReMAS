from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ReMAS.benchmark.benchmark import Benchmark
from ReMAS.compile.compiler import TopologyCompiler
from ReMAS.compile.scenario_describer import ScenarioDescriber
from ReMAS.compile.selector import CompilationSelector
from ReMAS.core.llm import LLMConfig
from ReMAS.core.persistence import PersistenceManager
from ReMAS.core.population import Member, Population
from ReMAS.core.topology import Topology
from ReMAS.evaluate.runner import WorkflowRunner
from ReMAS.evaluate.utils import reconstruct_execution_tokens
from ReMAS.search.mutator import TopologyMutator


@dataclass
class RunResult:
    best_member: Member
    generation_reached: int


# Minimal single-agent baseline seed.
SEED_TOPOLOGY = Topology(
    topology="node(N1, cot)",
    structural_rationale=(
        "Minimal single-agent baseline: one reasoning step that receives the "
        "scenario input and produces the final output."
    ),
)


class RobustOptimizer:
    """
    Full evolutionary topology search.

    topology_llm  : LLMConfig  - used by the mutator (high temperature, structural diversity)
    compiler_llm  : LLMConfig  - used by compiler, scenario describer, and prompt proposal (low temperature, precise)
    executor_llm  : LLMConfig  - used by the workflow runner to execute compiled workflows
    """

    def __init__(
        self,
        topology_llm: LLMConfig,
        compiler_llm: LLMConfig,
        executor_llm: LLMConfig,
        benchmark: Benchmark,
        scenarios: list[dict],
        task_description: str,
        output_dir: Path,
        population_size: int = 16,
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
        benchmark_config: dict | None = None,
        seed_topology: Topology | str | None = None,
        fixed_compilation_budget: bool = False,
    ) -> None:
        self._scenarios = scenarios
        self._task_description = task_description
        self._generation_limit = generation_limit
        self._fitness_threshold = fitness_threshold
        self._benchmark = benchmark
        self._benchmark_config = dict(benchmark_config or {})
        self._final_eval_examples = final_eval_examples
        self._mutations_per_generation = mutations_per_generation
        self._token_budget = token_budget
        self._token_penalty_lambda = token_penalty_lambda
        self._enable_prompt_optimization = enable_prompt_optimization
        self._seed = seed
        if population_size < 1:
            raise ValueError("population_size must be at least 1.")
        self._population_size = population_size
        self._max_topology_nodes = max_topology_nodes
        self._compilations_per_scenario = compilations_per_scenario
        if seed_topology is None:
            self._seed_topology = SEED_TOPOLOGY.model_copy(deep=True)
        elif isinstance(seed_topology, Topology):
            self._seed_topology = seed_topology.model_copy(deep=True)
        elif isinstance(seed_topology, str) and seed_topology.strip():
            self._seed_topology = Topology(topology=seed_topology)
        else:
            raise ValueError("seed_topology must be a non-empty topology DSL string or Topology.")
        self._fixed_compilation_budget = bool(fixed_compilation_budget)
        self._topology_llm = topology_llm
        self._compiler_llm = compiler_llm
        self._executor_model = executor_llm.model
        self._rng = random.Random(seed)
        self._persistence = PersistenceManager(output_dir=output_dir, scenarios=scenarios)

        if api_concurrency < 1:
            raise ValueError("api_concurrency must be at least 1.")
        self._api_concurrency = api_concurrency
        self._api_sem = asyncio.Semaphore(api_concurrency)

        self._mutator = TopologyMutator(config=topology_llm, api_sem=self._api_sem)
        self._describer = (
            ScenarioDescriber(config=compiler_llm, api_sem=self._api_sem)
            if enable_scenario_grounding
            else None
        )
        compiler = TopologyCompiler(config=compiler_llm, api_sem=self._api_sem)
        runner = WorkflowRunner(executor_config=executor_llm, api_sem=self._api_sem)

        self._selector = CompilationSelector(
            compiler=compiler,
            runner=runner,
            benchmark=benchmark,
            compilations_per_scenario=compilations_per_scenario,
            fixed_compilation_budget=self._fixed_compilation_budget,
        )
        self._population = Population(max_size=population_size)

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
                "benchmark_config": self._benchmark_config,
                "seed_topology": self._seed_topology.topology,
                "fixed_compilation_budget": self._fixed_compilation_budget,
                "population_size": self._population_size,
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
            search_mode = scenario.get("search_mode", "test")
            pool = bench.get_data_by_mode(mode=search_mode)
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

        # Fixed single-node baseline seed:
        self._persistence.save_seeder_output([self._seed_topology])
        seed_members = [self._member(topology=self._seed_topology, generation=0)]
        for member in seed_members:
            self._persistence.save_member(member)

        await asyncio.gather(
            *[self._compile_member(member, eval_data) for member in seed_members]
        )
        for member in seed_members:
            self._population.add(member)
        self._persistence.save_generation(generation=0, population=self._population)
        mutation_history = list(seed_members)

        generation = 1
        while generation <= self._generation_limit:
            best = self._population.best
            if best and best.fitness is not None and best.fitness >= self._fitness_threshold:
                break

            parents = self._population.select_parents(self._mutations_per_generation)
            if not parents:
                break

            child_topologies = await asyncio.gather(
                *[
                    self._mutator.mutate(
                        parent,
                        generation,
                        max_nodes=self._max_topology_nodes,
                        history=mutation_history,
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
            mutation_history.extend(children)
            self._population.next_generation(children)
            self._persistence.save_generation(generation, self._population)

            generation += 1

        best_member = self._population.best
        if best_member is None:
            raise RuntimeError("No evaluated members were produced.")

        generation_reached = generation - 1
        self._persistence.save_final_results(generation_reached, self._population)

        mutator_tok  = self._mutator.total_tokens()
        compiler_tok = self._selector.total_tokens()

        exec_prompt = exec_completion = 0
        for meta_file in self._persistence.members_dir().glob("*/*/candidates/*/meta.json"):
            qe = json.loads(meta_file.read_text(encoding="utf-8")).get("quick_eval")
            if qe is None:
                continue
            prompt_tokens, completion_tokens = reconstruct_execution_tokens(qe)
            exec_prompt += prompt_tokens
            exec_completion += completion_tokens
        executor_tok = {
            "prompt_tokens":     exec_prompt,
            "completion_tokens": exec_completion,
            "total":             exec_prompt + exec_completion,
        }

        total_tok = {
            "prompt_tokens":     mutator_tok["prompt_tokens"]     + compiler_tok["prompt_tokens"]     + exec_prompt,
            "completion_tokens": mutator_tok["completion_tokens"] + compiler_tok["completion_tokens"] + exec_completion,
            "total":             mutator_tok["total"]             + compiler_tok["total"]             + executor_tok["total"],
        }
        self._persistence.save_token_usage({
            "mutator":   mutator_tok,
            "compiler":  compiler_tok,
            "execution": executor_tok,
            "total":     total_tok,
        })

        return RunResult(
            best_member=best_member,
            generation_reached=generation_reached,
        )

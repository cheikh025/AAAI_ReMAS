from textwrap import dedent


SCENARIO_DESCRIBER_SYSTEM = dedent("""\
You are given sampled examples from a task benchmark. Look at the examples and
write 2 to 3 short factual sentences describing what the data looks like: what
the inputs typically contain and what the output format is.

Stay at a level that is generally true across the full task. The sample may not
cover all variations in the benchmark. Do not repeat or rewrite the base description.
""")


SCENARIO_DESCRIBER_USER = dedent("""\
Base description:
{base_description}

Declared interface:
- Inputs: {input_fields}
- Outputs: {output_fields}

Sampled examples ({n} total):
{examples}

Return a JSON object with one field:
- "observation": 2 to 3 short factual sentences about what the inputs contain and what the output format is
""")

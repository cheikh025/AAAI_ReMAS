"""Direct SciCode subproblem evaluator.

This follows the official SciCode evaluator: combine generated code with the
official tests and numerical targets, then execute the resulting Python file in
a subprocess.  SciCode does not require Docker for evaluation.

The numeric-target loader lives in the dependency-light ``ReMAS.scicode_h5``
module. The per-subproblem subprocess imports it from there (see
``evaluate_step``) so it pulls in only h5py/scipy instead of the full
``ReMAS.benchmark`` package, which eagerly imports ``datasets``/``torch`` and
would cost several seconds of startup per subprocess.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Re-exported for backward compatibility. The evaluation subprocess imports it
# from ``ReMAS.scicode_h5`` directly (see evaluate_step) to skip the heavy
# ``ReMAS.benchmark`` package __init__.
from ReMAS.scicode_h5 import process_hdf5_to_tuple

__all__ = ["SciCodeEvaluator", "process_hdf5_to_tuple"]


class SciCodeEvaluator:
    """Evaluate one assembled SciCode subproblem using the official test logic."""

    def __init__(
        self,
        h5py_file: str | os.PathLike[str],
        timeout: int = 1800,
    ) -> None:
        self.h5py_file = Path(h5py_file).expanduser().resolve()
        self.timeout = timeout

    def ensure_ready(self) -> None:
        if not self.h5py_file.is_file():
            raise FileNotFoundError(
                "SciCode numeric test data is missing. Download the official "
                f"test_data.h5 and save it at: {self.h5py_file}"
            )

    def evaluate_step(self, step: dict[str, Any], code: str) -> dict[str, Any]:
        self.ensure_ready()
        step_id = str(step["step_number"])
        tests = list(step.get("test_cases") or [])

        with tempfile.TemporaryDirectory(prefix=f"remas_scicode_{step_id}_") as tmp:
            script_path = Path(tmp) / f"{step_id}.py"
            lines = [code.rstrip(), ""]
            lines.extend(
                [
                    "from ReMAS.scicode_h5 import process_hdf5_to_tuple",
                    (
                        "targets = process_hdf5_to_tuple("
                        f"{step_id!r}, {len(tests)}, {str(self.h5py_file)!r})"
                    ),
                    "",
                ]
            )
            for index, test in enumerate(tests):
                lines.append(f"target = targets[{index}]")
                lines.append("")
                lines.extend(str(test).splitlines())
            script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            env = os.environ.copy()
            project_root = str(Path(__file__).resolve().parents[2])
            existing_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                project_root
                if not existing_pythonpath
                else os.pathsep.join([project_root, existing_pythonpath])
            )

            try:
                completed = subprocess.run(
                    [sys.executable, str(script_path)],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=tmp,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                return {
                    "passed": False,
                    "status": "timeout",
                    "returncode": None,
                    "stdout": exc.stdout or "",
                    "stderr": exc.stderr or "",
                }

        return {
            "passed": completed.returncode == 0,
            "status": "pass" if completed.returncode == 0 else "fail",
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

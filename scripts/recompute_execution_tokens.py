"""
Recompute true execution token spend from saved artifacts.

Walks: members/<member_id>/<scenario_id>/candidates/<cand_id>/meta.json
Sums quick_eval.avg_tokens * n_token_units for every candidate (winner +
losers, all members including pruned ones). Older artifacts fall back first to
n_scored_units and then to n_examples. Full prompt/completion split is available
directly — no derived loser fields needed.

Usage:
    python scripts/recompute_execution_tokens.py artifacts/mmlu_pro
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ReMAS.evaluate.utils import reconstruct_execution_tokens


def recompute(run_dir: Path) -> None:
    members_dir = run_dir / "members"
    if not members_dir.exists():
        print(f"No members/ directory found in {run_dir}")
        sys.exit(1)

    exec_prompt = 0
    exec_completion = 0
    n_candidates = 0
    skipped = 0

    per_member: dict[str, dict] = {}

    for meta_file in sorted(members_dir.glob("*/*/candidates/*/meta.json")):
        parts = meta_file.parts
        member_id   = parts[-5]
        scenario_id = parts[-4]
        cand_id     = parts[-2]

        data = json.loads(meta_file.read_text(encoding="utf-8"))
        qe = data.get("quick_eval")
        if qe is None:
            skipped += 1
            continue

        p, c = reconstruct_execution_tokens(qe)

        exec_prompt     += p
        exec_completion += c
        n_candidates    += 1

        key = (member_id, scenario_id)
        if key not in per_member:
            per_member[key] = {"prompt": 0, "completion": 0, "candidates": []}
        per_member[key]["prompt"]     += p
        per_member[key]["completion"] += c
        per_member[key]["candidates"].append(cand_id)

    exec_total = exec_prompt + exec_completion

    n_members   = len({k[0] for k in per_member})
    n_scenarios = len(per_member)

    print(f"\n=== Execution token recompute (candidate meta.json): {run_dir} ===")
    print(f"Members found    : {n_members}")
    print(f"Member-scenarios : {n_scenarios}")
    print(f"Candidates summed: {n_candidates}  (skipped {skipped} with null quick_eval)")
    print()
    print(f"Prompt tokens    : {exec_prompt:>12,}")
    print(f"Completion tokens: {exec_completion:>12,}")
    print(f"-" * 45)
    print(f"True exec total  : {exec_total:>12,}")

    usage_file = run_dir / "token_usage.json"
    if usage_file.exists():
        saved = json.loads(usage_file.read_text(encoding="utf-8"))
        saved_exec = saved.get("execution", {})
        saved_total = saved_exec.get("total", 0)
        diff = exec_total - saved_total
        label = "Undercounting by" if diff > 0 else "Overcounting by"
        print()
        print(f"Saved exec total : {saved_total:>12,}  (from token_usage.json)")
        print(f"{label:<17}: {abs(diff):>12,}")

    print()
    print("Per-member breakdown:")
    col = max(len(k[1]) for k in per_member) if per_member else 10
    print(f"  {'member':<12}  {'scenario':<{col}}  {'candidates':<14}  {'prompt':>10}  {'completion':>12}  {'total':>10}")
    print(f"  {'-'*12}  {'-'*col}  {'-'*14}  {'-'*10}  {'-'*12}  {'-'*10}")
    for (mid, sid), m in sorted(per_member.items()):
        t = m["prompt"] + m["completion"]
        cands = ", ".join(sorted(m["candidates"]))
        print(f"  {mid:<12}  {sid:<{col}}  {cands:<14}  {m['prompt']:>10,}  {m['completion']:>12,}  {t:>10,}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/mmlu_pro")
    recompute(path)

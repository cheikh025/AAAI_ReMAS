from __future__ import annotations

import json

from pydantic import BaseModel


class Topology(BaseModel):
    topology: str
    structural_rationale: str = ""

    def to_prompt_dict(self) -> dict:
        return {"topology": self.topology}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_prompt_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Topology":
        return cls(
            topology=d.get("topology", ""),
            structural_rationale=d.get("structural_rationale", ""),
        )

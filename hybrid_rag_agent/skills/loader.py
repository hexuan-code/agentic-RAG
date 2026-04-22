from __future__ import annotations

import re
import shutil
from pathlib import Path


class SkillsLoader:
    def __init__(self, builtin_dir: Path, workspace_dir: Path):
        self.builtin_dir = builtin_dir
        self.workspace_dir = workspace_dir

    def list_skills(self) -> list[dict[str, str]]:
        seen: set[str] = set()
        items: list[dict[str, str]] = []
        for source, base_dir in (("workspace", self.workspace_dir), ("builtin", self.builtin_dir)):
            if not base_dir.exists():
                continue
            for skill_dir in sorted(base_dir.iterdir()):
                skill_file = skill_dir / "SKILL.md"
                if skill_dir.is_dir() and skill_file.exists() and skill_dir.name not in seen:
                    items.append(
                        {
                            "name": skill_dir.name,
                            "source": source,
                            "path": str(skill_file),
                            "description": self._extract_description(skill_file.read_text(encoding="utf-8")),
                        }
                    )
                    seen.add(skill_dir.name)
        return items

    def load_skill(self, name: str) -> str | None:
        for base_dir in (self.workspace_dir, self.builtin_dir):
            skill_file = base_dir / name / "SKILL.md"
            if skill_file.exists():
                return skill_file.read_text(encoding="utf-8")
        return None

    def build_context(self, enabled_skills: list[str]) -> str:
        blocks: list[str] = []
        for name in enabled_skills:
            content = self.load_skill(name)
            if content:
                blocks.append(f"## Skill: {name}\n\n{content}")
        return "\n\n---\n\n".join(blocks)

    def install_from_directory(self, source_dir: Path) -> Path:
        target_dir = self.workspace_dir / source_dir.name
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if target_dir.exists():
            raise FileExistsError(f"Skill already exists: {target_dir}")
        shutil.copytree(source_dir, target_dir)
        return target_dir

    @staticmethod
    def _extract_description(content: str) -> str:
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                content = parts[2]
        lines = [line.strip() for line in content.splitlines()]
        cleaned = [line for line in lines if line and not line.startswith("#")]
        if not cleaned:
            return ""
        description = cleaned[0]
        description = re.sub(r"\s+", " ", description)
        return description[:160]

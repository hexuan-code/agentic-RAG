from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx


class GitHubSkillInstaller:
    def __init__(self, workspace_skills_dir: Path):
        self.workspace_skills_dir = workspace_skills_dir

    def install(self, repo: str, skill_path: str, ref: str = "main") -> Path:
        owner, name = repo.split("/", 1)
        url = f"https://codeload.github.com/{owner}/{name}/zip/refs/heads/{ref}"
        self.workspace_skills_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            zip_path = tmp_path / "repo.zip"
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
                zip_path.write_bytes(response.content)

            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(tmp_path)

            repo_root = next(tmp_path.glob(f"{name}-{ref}*"), None)
            if repo_root is None:
                matches = [p for p in tmp_path.iterdir() if p.is_dir()]
                if not matches:
                    raise FileNotFoundError("Downloaded archive did not contain a repository directory.")
                repo_root = matches[0]

            source_dir = repo_root / skill_path
            if not source_dir.exists():
                raise FileNotFoundError(f"Skill path not found in repo: {skill_path}")
            if not (source_dir / "SKILL.md").exists():
                raise FileNotFoundError(f"SKILL.md not found under: {source_dir}")

            target_dir = self.workspace_skills_dir / source_dir.name
            if target_dir.exists():
                raise FileExistsError(f"Skill already exists: {target_dir}")
            shutil.copytree(source_dir, target_dir)
            return target_dir

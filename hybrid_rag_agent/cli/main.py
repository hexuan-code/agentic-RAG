from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from hybrid_rag_agent.agent.service import HybridAgentService
from hybrid_rag_agent.config.schema import AppConfig
from hybrid_rag_agent.skills.installer import GitHubSkillInstaller

app = typer.Typer(help="Hybrid RAG + live web search agent")
console = Console()


def _safe_console_text(text: str) -> str:
    try:
        text.encode("gbk")
        return text
    except UnicodeEncodeError:
        return text.encode("gbk", errors="replace").decode("gbk")


def _load_service(config_path: str | None) -> HybridAgentService:
    config = AppConfig.load(config_path)
    return HybridAgentService(config)


@app.command()
def ingest(config: str | None = typer.Option(None, help="Path to config file")) -> None:
    service = _load_service(config)
    count = service.ingest()
    console.print(f"Indexed {count} documents into [bold]{service.config.workspace.index_dir}[/bold].")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask the hybrid agent"),
    config: str | None = typer.Option(None, help="Path to config file"),
    skill: list[str] | None = typer.Option(None, "--skill", help="Enable one or more skills"),
    session: str = typer.Option("cli", "--session", help="Conversation session id"),
) -> None:
    async def _progress(message: str) -> None:
        console.print(f"[cyan][阶段][/cyan] {_safe_console_text(message)}")

    async def _run():
        service = _load_service(config)
        try:
            result = await service.answer(
                question,
                enabled_skills=skill or None,
                progress_callback=_progress,
                session_id=session,
            )
            return result
        finally:
            await service.close()

    result = asyncio.run(_run())
    console.print(_safe_console_text(result.answer))

    table = Table(title="Route Summary")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Mode", result.route.mode.value)
    table.add_row("Reason", _safe_console_text(result.route.reason))
    table.add_row("Skills Used", _safe_console_text(", ".join(result.applied_skills) if result.applied_skills else "(none)"))
    table.add_row("Evidence Count", str(len(result.evidence)))
    table.add_row("Sources", str(len(result.sources)))
    console.print(table)

    if result.sources:
        source_table = Table(title="Structured Sources")
        source_table.add_column("Type")
        source_table.add_column("Title")
        source_table.add_column("URL")
        source_table.add_column("Score")
        for source in result.sources:
            source_table.add_row(
                _safe_console_text(source.source_type),
                _safe_console_text(source.title[:60]),
                _safe_console_text((source.url or "")[:80]),
                "" if source.evidence_score is None else f"{source.evidence_score:.2f}",
            )
        console.print(source_table)


@app.command("list-skills")
def list_skills(config: str | None = typer.Option(None, help="Path to config file")) -> None:
    service = _load_service(config)
    rows = service.skills.list_skills()
    table = Table(title="Installed Skills")
    table.add_column("Name")
    table.add_column("Source")
    table.add_column("Path")
    for row in rows:
        table.add_row(row["name"], row["source"], row["path"])
    console.print(table)


@app.command("list-mcp-tools")
def list_mcp_tools(config: str | None = typer.Option(None, help="Path to config file")) -> None:
    async def _run() -> list[str]:
        service = _load_service(config)
        try:
            await service.mcp.connect()
            return service.mcp.list_tools()
        finally:
            await service.close()

    for name in asyncio.run(_run()):
        console.print(name)


@app.command("install-skill")
def install_skill(
    source_dir: str = typer.Argument(..., help="Local downloaded skill directory containing SKILL.md"),
    config: str | None = typer.Option(None, help="Path to config file"),
) -> None:
    service = _load_service(config)
    installed = service.skills.install_from_directory(Path(source_dir))
    console.print(f"Installed skill into [bold]{installed}[/bold].")


@app.command("install-skill-github")
def install_skill_github(
    repo: str = typer.Option(..., help="GitHub repo, for example zhaono1/agent-playbook"),
    path: str = typer.Option(..., help="Path to the skill directory inside the repo"),
    ref: str = typer.Option("main", help="Branch or ref"),
    config: str | None = typer.Option(None, help="Path to config file"),
) -> None:
    service = _load_service(config)
    installer = GitHubSkillInstaller(Path(service.config.workspace.skills_dir))
    installed = installer.install(repo=repo, skill_path=path, ref=ref)
    console.print(f"Installed GitHub skill into [bold]{installed}[/bold].")


if __name__ == "__main__":
    app()

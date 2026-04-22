from __future__ import annotations

import json
from pathlib import Path


class ConversationHistoryStore:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def load(self, session_id: str) -> list[dict[str, str]]:
        path = self.base_dir / f"{session_id}.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        history = self.load(session_id)
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_message})
        path = self.base_dir / f"{session_id}.json"
        path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

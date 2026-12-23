"""Local, per-workspace project notes and discovered project metadata."""

import hashlib
from pathlib import Path
import sqlite3
from contextlib import closing

STORE = Path(__file__).resolve().parents[1] / ".devpilot" / "projects.sqlite"


def notes(runtime, action="list", text=""):
    key = hashlib.sha256(str(runtime.workspace).encode()).hexdigest()
    if action == "list" and not STORE.exists():
        return []
    STORE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(STORE)) as db, db:
        STORE.chmod(0o600)
        db.execute(
            "CREATE TABLE IF NOT EXISTS notes (workspace TEXT, note TEXT, UNIQUE(workspace,note))"
        )
        if action == "remember" and text.strip():
            db.execute(
                "INSERT OR IGNORE INTO notes VALUES (?,?)", (key, text.strip()[:600])
            )
        if action == "forget":
            if text == "all":
                db.execute("DELETE FROM notes WHERE workspace=?", (key,))
            elif text.isdigit():
                db.execute(
                    "DELETE FROM notes WHERE workspace=? AND rowid=?", (key, int(text))
                )
        if action == "profile":
            db.execute(
                "DELETE FROM notes WHERE workspace=? AND note LIKE 'Detected project:%'",
                (key,),
            )
            db.execute(
                "INSERT INTO notes VALUES (?,?)",
                (key, "Detected project: " + text[:500]),
            )
        return db.execute(
            "SELECT rowid,note FROM notes WHERE workspace=? ORDER BY rowid DESC LIMIT 20",
            (key,),
        ).fetchall()


def context(runtime):
    return "\n".join(text for _, text in notes(runtime)[:6])[:1400]

# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["pgserver==0.1.4"]
# ///
"""Local PostgreSQL helper for DevPilot. Run with uv run scripts/postgres.py."""
import os
import signal
from pathlib import Path

import pgserver

os.umask(0o077)
base = Path(__file__).resolve().parents[1] / ".devpilot"
base.mkdir(exist_ok=True, mode=0o700)
data = base / "postgres"
data.mkdir(exist_ok=True, mode=0o700)
if data.stat().st_mode & 0o077:
    raise SystemExit("PostgreSQL requires a private data directory (mode 700).")
server = pgserver.get_server(data)
uri = base / "postgres.uri"


def stop(*_):
    raise SystemExit(0)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    uri.write_text(server.get_uri())
    print("DevPilot PostgreSQL ready. Keep this terminal open. Ctrl+C stops it.", flush=True)
    while True:
        signal.pause()
finally:
    uri.unlink(missing_ok=True)
    server.cleanup()

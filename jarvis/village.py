"""
The village, live: a small web server on this Mac that shows what Jarvis is doing (Phase 6).

    python -m jarvis.village          (second Terminal window, next to Jarvis himself)

It opens http://127.0.0.1:8765 in the browser. While Jarvis runs in any mode (text, --voice, --listen),
this program follows his session logs and passes new lines on to village/village.js, which acts them out.
Jarvis himself does not know about it: nothing changes in his code, and he keeps working without it.

The same server gives the Jarvis interface at http://127.0.0.1:8765/hud (Phase 7, jarvis/hud.py).

Privacy: only this Mac can reach the page (127.0.0.1), and the village only hears THAT something happened
(which agent, which tool, did it work, how long). What sir said, the answers and the calendar stay in the log.
The HUD does show the question and the answer (sir's choice): /hud/events answers only to a page of this server.
"""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from jarvis.core.config import PROJECT_ROOT

PORT = 8765
PAGE_FILES = {   # the only files this server gives away
    "/": ("index.html", "text/html; charset=utf-8"),
    "/village.js": ("village.js", "text/javascript; charset=utf-8"),
    "/sprites.js": ("sprites.js", "text/javascript; charset=utf-8"),
    "/hud": ("hud.html", "text/html; charset=utf-8"),          # the Jarvis interface (Phase 7), village inside
    "/hud.js": ("hud.js", "text/javascript; charset=utf-8"),
}


def to_village(record: dict) -> dict | None:
    """Turn one log line into what the village may know. None = not interesting for the village."""
    role = record.get("role")
    if role in ("user", "assistant"):
        return {"role": role}                             # only that it happened, never the text
    if role == "tool":
        return {"role": "tool",
                "tool": record.get("tool"),
                "agent": record.get("agent") or "jarvis",
                "success": bool(record.get("success")),
                "declined": record.get("confirmed") is False,   # sir said no: that is not a failure
                "duration_s": record.get("duration_s") or 0}
    return None


class LogFollower:
    """Reads only what is NEW in logs/session_*.jsonl since the follower started (like `tail -f`)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.position = {path: path.stat().st_size for path in self._files()}   # skip everything from before
        self.events = []                                  # everything seen so far; an event's number = its index
        self.lock = threading.Lock()                      # two browser tabs may ask at the same time

    def _files(self) -> list[Path]:
        return sorted(self.folder.glob("session_*.jsonl"))

    def _read_new(self, path: Path) -> None:
        start = self.position.get(path, 0)                # a file we did not know yet: from the beginning
        if path.stat().st_size <= start:
            return
        with path.open("rb") as file:
            file.seek(start)
            data = file.read()
        complete = data[:data.rfind(b"\n") + 1]           # a half-written last line waits for the next time
        self.position[path] = start + len(complete)
        for line in complete.splitlines():
            try:
                event = to_village(json.loads(line))
            except (ValueError, AttributeError):          # broken line: skip it, keep following
                continue
            if event:
                self.events.append(event)

    def since(self, number: int | None) -> dict:
        """The events from this number on, and the number to ask for next time. None = only tell me the number."""
        with self.lock:
            for path in self._files():
                try:
                    self._read_new(path)
                except OSError:                           # e.g. the file was just removed
                    continue
            total = len(self.events)
            if number is None:
                number = total
            return {"next": total, "events": self.events[number:]}


def make_handler(follower: LogFollower, page_folder: Path, live=None, health=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Another website could try to read this server through the browser: only accept our own address.
            host = (self.headers.get("Host") or "").split(":")[0]
            if host not in ("127.0.0.1", "localhost"):
                return self.reply(403, "text/plain", b"Only for this Mac.")
            url = urlparse(self.path)
            if url.path == "/events":
                after = parse_qs(url.query).get("after", [""])[0]
                answer = follower.since(int(after) if after.isdecimal() else None)
                return self.reply(200, "application/json", json.dumps(answer).encode())
            if url.path in ("/hud/events", "/hud/systems") and live is not None:
                # Browsers say where a request comes from: another website gets nothing, not even the waiting time.
                if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                    return self.reply(403, "text/plain", b"Only for the HUD.")
                if url.path == "/hud/systems":
                    return self.reply(200, "application/json", json.dumps(health.report()).encode())
                query = {key: values[0] for key, values in parse_qs(url.query).items()}
                after = query.get("after", "")
                answer = live.news(query.get("session", ""), int(after) if after.isdecimal() else 0,
                                   {"true": True, "false": False}.get(query.get("alive")))
                return self.reply(200, "application/json", json.dumps(answer).encode())
            if url.path in PAGE_FILES:
                name, kind = PAGE_FILES[url.path]
                return self.reply(200, kind, (page_folder / name).read_bytes())
            self.reply(404, "text/plain", b"Not found.")

        def reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")     # always the newest version after a reload
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):   # the tab was closed halfway
                pass

        def log_message(self, *args):                     # no line in the Terminal for every request
            pass

    return Handler


def make_server(log_folder: Path, page_folder: Path, port: int = PORT) -> ThreadingHTTPServer:
    from jarvis.hud import Health, LiveFollower      # here, not at the top: jarvis/autostart.py imports this file

    handler = make_handler(LogFollower(log_folder), page_folder, LiveFollower(log_folder), Health())
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m jarvis.village", description="Watch Jarvis work, live.")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)
    address = f"http://127.0.0.1:{args.port}"
    try:
        server = make_server(PROJECT_ROOT / "logs", PROJECT_ROOT / "village", args.port)
    except OSError:
        print(f"Port {args.port} is already in use. Is the village already running? Look at {address}")
        return
    print(f"The village is live at {address}\nNow start Jarvis in another window. Ctrl+C here stops the village.")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nThe village goes to sleep.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

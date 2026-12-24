"""Serve the agent progress board on the local machine."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DASHBOARD = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}


def read_state():
    tasks = []
    for file in sorted((DASHBOARD / "tasks").glob("*.json")):
        task = json.loads(file.read_text(encoding="utf-8"))
        if task.get("show_on_board", True):
            tasks.append(task)
    return {"tasks": tasks}


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond()

    def do_HEAD(self):
        self.respond(head=True)

    def respond(self, head=False):
        path = urlsplit(self.path).path
        try:
            if path == "/api/state":
                payload = json.dumps(read_state(), allow_nan=False).encode()
                mime = "application/json"
            elif path in ASSETS:
                file, mime = ASSETS[path]
                payload = (DASHBOARD / file).read_bytes()
            else:
                self.send_error(404)
                return
        except (OSError, ValueError) as exc:
            self.log_error("%s", exc)
            self.send_error(500, "Dashboard data could not be read")
            return

        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head:
            self.wfile.write(payload)

    def log_request(self, code="-", size="-"):
        if str(code).startswith(("4", "5")):
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8873)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
        print(f"Agent progress at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

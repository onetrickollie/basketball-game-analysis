"""Serve agent progress and video reviews on the local machine."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

DASHBOARD = Path(__file__).resolve().parent
PROJECT = DASHBOARD.parent
LATEST_RUN = "runs/duke-ttu-tip-to-10min"
RIM_DEMO = "runs/archive/five-minute-benchmarks/rim-benchmark"
REVIEW_LINKS = {
    "/review": f"/{LATEST_RUN}/automatic-run/review.html",
    "/rim-demo": f"/{RIM_DEMO}/rim-review.html",
    "/annotate": "/basketball_analysis/web/annotate.html",
}
POSSESSION_REVIEW = f"/{LATEST_RUN}/possession-run/review.html"
MEDIA_DIRS = tuple(PROJECT / folder for folder in (LATEST_RUN, RIM_DEMO, "assets/videos"))
MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".json": "application/json",
    ".csv": "text/csv; charset=utf-8",
    ".jpg": "image/jpeg",
    ".mp4": "video/mp4",
}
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


def review_target(path):
    if path == "/review":
        try:
            page = (PROJECT / POSSESSION_REVIEW.lstrip("/")).read_text(encoding="utf-8")
        except FileNotFoundError:
            pass
        else:
            if '<div class="event-evidence" id="automatic-player-review">' in page:
                return POSSESSION_REVIEW
    return REVIEW_LINKS[path]


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond()

    def do_HEAD(self):
        self.respond(head=True)

    def respond(self, head=False):
        path = unquote(urlsplit(self.path).path)
        try:
            if path == "/api/state":
                payload = json.dumps(read_state(), allow_nan=False).encode()
                mime = "application/json"
            elif path in ASSETS:
                file, mime = ASSETS[path]
                payload = (DASHBOARD / file).read_bytes()
            elif path in REVIEW_LINKS:
                target = review_target(path)
                self.send_response(302)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            else:
                file = (PROJECT / path.lstrip("/")).resolve()
                allowed = file == PROJECT / REVIEW_LINKS["/annotate"].lstrip("/")
                if file.suffix in MEDIA_TYPES and (allowed or any(file.is_relative_to(folder) for folder in MEDIA_DIRS)):
                    self.serve_media(file, head)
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

    def serve_media(self, file, head):
        try:
            source = file.open("rb")
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            self.send_error(404)
            return

        with source:
            size = file.stat().st_size
            start, end = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header:
                try:
                    unit, spec = range_header.split("=", 1)
                    first, last = spec.split("-", 1)
                    if unit != "bytes":
                        raise ValueError
                    if first:
                        start = int(first)
                        end = min(end, int(last)) if last else end
                    else:
                        start = max(0, size - int(last))
                    if not 0 <= start <= end < size:
                        raise ValueError
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

            remaining = end - start + 1
            self.send_response(206 if range_header else 200)
            self.send_header("Content-Type", MEDIA_TYPES[file.suffix])
            self.send_header("Content-Length", str(remaining))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if range_header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head:
                return
            source.seek(start)
            try:
                while remaining:
                    chunk = source.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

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

"""Loopback-only web server for the Qure Lab demo."""

import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from model import predict


ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "4173"))
MAX_BODY_BYTES = 8 * 1024


def _json_bytes(payload):
    return json.dumps(payload, allow_nan=False).encode("utf-8")


class QureHandler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_text(self, status, message, headers=None):
        body = message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if headers:
            for name, value in headers.items():
                self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self._send_text(404, "Not found")
            return

        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("application/json"):
            self._send_json(415, {"error": "Send prediction inputs as application/json."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
            if content_length < 0:
                raise ValueError("Invalid content length.")
        except ValueError:
            self._send_json(400, {"error": "A valid Content-Length header is required."})
            return

        if content_length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": "Request body must be 8 KB or smaller."})
            return

        try:
            raw_body = self.rfile.read(content_length)
            if len(raw_body) != content_length:
                self._send_json(400, {"error": "Request body was incomplete."})
                return
            features = json.loads(raw_body.decode("utf-8"))
            result = predict(features)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
        except (TypeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
        except Exception:
            self.log_error("Prediction request failed")
            self._send_json(500, {"error": "The local prediction service encountered an error."})
        else:
            self._send_json(200, result)

    def do_GET(self):
        self._serve_file()

    def do_HEAD(self):
        self._serve_file()

    def _serve_file(self):
        try:
            requested_path = unquote(urlsplit(self.path).path)
            if requested_path == "/":
                requested_path = "/index.html"
            file_path = (ROOT / requested_path.lstrip("/")).resolve()
            file_path.relative_to(ROOT)
        except (ValueError, OSError):
            self._send_text(403, "Forbidden")
            return

        if not file_path.is_file():
            self._send_text(404, "Not found")
            return

        try:
            contents = file_path.read_bytes()
        except OSError:
            self._send_text(500, "Unable to read requested file")
            return

        content_type, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix.lower() == ".js":
            content_type = "text/javascript"
        content_type = content_type or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8" if content_type.startswith("text/") else content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(contents)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(contents)

    def _unsupported_method(self):
        self._send_text(405, "Method not allowed", {"Allow": "GET, HEAD, POST"})

    do_PUT = _unsupported_method
    do_PATCH = _unsupported_method
    do_DELETE = _unsupported_method
    do_OPTIONS = _unsupported_method

    def log_message(self, format_string, *args):
        print("%s - %s" % (self.address_string(), format_string % args))


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), QureHandler)
    print(f"Qure Lab is running at http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Qure Lab.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

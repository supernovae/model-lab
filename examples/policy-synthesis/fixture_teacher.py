"""Local scripted teacher for the policy-synthesis smoke example."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = "scripted-policy-fixture"
BUILD_RULES = [
    {"action": "build", "where": {"ready": True, "built": False}},
    {"action": "test", "where": {"built": True, "tested": False}},
]
RERUN_RULES = [
    {"action": "repair", "where": {"repair_needed": True}},
    {"action": "rerun", "where": {"retryable": True, "passed": False}},
    {"action": "rerun", "where": {"repaired": True, "passed": False}},
]


class TeacherHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 128 * 1024:
            self.send_error(400)
            return
        try:
            request = json.loads(self.rfile.read(length))
            prompt = request["messages"][-1]["content"]
            if request["model"] != MODEL or not isinstance(prompt, str):
                raise ValueError("expected fixture model and user prompt")
        except KeyError, IndexError, TypeError, ValueError:
            self.send_error(400)
            return
        rules = []
        if "Simulator source and scoring" in prompt or "development feedback" in prompt:
            rules = BUILD_RULES if prompt.startswith("Build and test") else RERUN_RULES
        program = json.dumps({"rules": rules, "default": {"action": "stop"}})
        body = json.dumps(
            {
                "model": MODEL,
                "choices": [{"message": {"content": program}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8719)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), TeacherHandler) as server:
        print(
            f"Fixture teacher listening on 127.0.0.1:{server.server_port}", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

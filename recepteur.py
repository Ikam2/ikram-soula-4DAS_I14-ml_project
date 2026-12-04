import hashlib
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from prefect.deployments import run_deployment

SECRET = os.environ["WEBHOOK_SECRET"].encode()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        digest = hmac.new(SECRET, body, hashlib.sha256).hexdigest()
        received = self.headers.get("X-Hub-Signature-256", "")
        if self.path != "/webhook":
            return self.reply(404)
        if not hmac.compare_digest("sha256=" + digest, received):
            return self.reply(401)
        if self.headers.get("X-GitHub-Event") == "push":
            if json.loads(body).get("ref") == "refs/heads/main":
                run_deployment("all/ml-pipeline-all", timeout=0)
        self.reply(200)

    def reply(self, code):
        self.send_response(code)
        self.end_headers()


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()

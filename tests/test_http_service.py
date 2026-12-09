"""Focused unit tests for the standalone AIDB HTTP service and OAW remote HTTP adapter."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "adapters" / "oaw" / "src"))

try:
    from fastapi.testclient import TestClient
    from service.app import ServiceSettings, TokenPrincipal, create_app
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx not installed in this Python environment")
class AidbHttpServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.state_dir = Path(self._tmp.name)
        self.settings = ServiceSettings(
            python_path=sys.executable,
            aidb_root=str(REPO_ROOT),
            config_path=str(self.state_dir / "postgres.yaml"),
            state_dir=self.state_dir,
            tokens=(
                TokenPrincipal(token="write-secret", role="write", owner="alice"),
                TokenPrincipal(token="read-secret", role="read", owner="bob"),
            ),
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auth_enforced_for_read_and_write(self) -> None:
        self.assertEqual(self.client.get("/v1/status").status_code, 401)
        self.assertEqual(
            self.client.get("/v1/status", headers={"Authorization": "Bearer wrong"}).status_code,
            401,
        )
        resp = self.client.post(
            "/v1/archive/upload",
            headers={"Authorization": "Bearer read-secret"},
            files=[("files", ("vasprun.xml", b"<modeling/>", "application/xml"))],
        )
        self.assertEqual(resp.status_code, 403)

    def test_upload_rejects_missing_vasprun_and_traversal(self) -> None:
        headers = {"Authorization": "Bearer write-secret"}
        resp = self.client.post(
            "/v1/archive/upload",
            headers=headers,
            files=[("files", ("OUTCAR", b"text", "text/plain"))],
        )
        self.assertEqual(resp.status_code, 400)

        resp2 = self.client.post(
            "/v1/archive/upload",
            headers=headers,
            files=[("files", ("../vasprun.xml", b"<modeling/>", "application/xml"))],
        )
        self.assertEqual(resp2.status_code, 400)

    def test_upload_single_and_tarball_cleans_up_staging(self) -> None:
        headers = {"Authorization": "Bearer write-secret"}
        seen: list[tuple[str, dict]] = []

        def fake_execute(op, args, trusted_context, runtime):
            seen.append((op, dict(args)))
            return {"status": "complete", "record_id": "rec-123"}

        with patch("service.app.operations.execute", side_effect=fake_execute):
            resp = self.client.post(
                "/v1/archive/upload",
                headers=headers,
                data={"label": "acs-jobs/si-vasp-scf"},
                files=[("files", ("si-vasp-scf/vasprun.xml", b"<modeling/>", "application/xml"))],
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "complete")
            self.assertEqual(body["submitted_by"], "alice")
            self.assertEqual(body["source_label"], "acs-jobs/si-vasp-scf")
            self.assertEqual(seen[-1][0], "archive")

            # Also test .tar.gz bundle upload
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                data = b"<modeling/>"
                info = tarfile.TarInfo("run1/vasprun.xml")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            buf.seek(0)
            resp_tar = self.client.post(
                "/v1/archive/upload",
                headers=headers,
                files=[("files", ("bundle.tar.gz", buf.getvalue(), "application/gzip"))],
            )
            self.assertEqual(resp_tar.status_code, 200)
            self.assertEqual(resp_tar.json()["status"], "complete")

        uploads_dir = self.state_dir / "uploads"
        if uploads_dir.exists():
            self.assertEqual(list(uploads_dir.iterdir()), [])


class OawRemoteRunnerTests(unittest.TestCase):
    def test_remote_runner_query_status_and_upload(self) -> None:
        from oaw_aidb import runner

        received: list[tuple[str, str, str | None]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                received.append(("GET", self.path, self.headers.get("Authorization")))
                body = json.dumps({
                    "binding": {"state": "bound", "backend": "postgres", "writable": True, "default": True, "record_count": 1},
                    "readiness": {"read": {"ready": True, "missing": []}, "archive": {"ready": True, "missing": []}},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = self.rfile.read(length)
                received.append(("POST", self.path, self.headers.get("Authorization")))
                if self.path == "/v1/archive/upload":
                    assert b"vasprun.xml" in payload
                    resp = {"status": "complete", "record_id": "rec-upload-1"}
                else:
                    resp = {"status": "complete", "records": [{"record_id": "rec-upload-1"}]}
                body = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                class DummyResource:
                    node_id = "node-1"
                    storage_path = Path(tmp)
                    cancelled = threading.Event()

                env = {"OAW_AIDB_API_URL": f"http://127.0.0.1:{port}", "OAW_AIDB_API_TOKEN": "tok-123"}
                with patch.dict(os.environ, env, clear=False):
                    st = runner.inspect_status(DummyResource(), {})
                    self.assertTrue(st["readiness"]["archive"]["ready"])
                    self.assertEqual(st["binding"]["record_count"], 1)

                    q = runner.execute_operation(DummyResource(), "query", {"conditions": {"limit": 5}})
                    self.assertEqual(q["status"], "complete")

                    arch = runner.execute_operation(
                        DummyResource(),
                        "archive",
                        {
                            "directory": "acs-jobs/si-vasp-scf",
                            "_uploaded_files": [
                                {
                                    "filename": "acs-jobs/si-vasp-scf/vasprun.xml",
                                    "content_b64": base64.b64encode(b"<modeling/>").decode("ascii"),
                                }
                            ],
                        },
                    )
                    self.assertEqual(arch["status"], "complete")
                    self.assertEqual(arch["record_id"], "rec-upload-1")
                    self.assertTrue(all(auth == "Bearer tok-123" for _, _, auth in received))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

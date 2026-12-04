import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

from maia.graph import build_graph
from maia.live import LiveRun, _dashboard_handler
from maia.models import Case, Hypothesis, Investigation, SearchRequest
from maia.providers import LocalEvidenceStore


class LiveRunTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.inputs = {"case": Case.model_validate_json(fixture.read_text(encoding="utf-8")),
                       "investigation": Investigation()}
        self.config = {"recursion_limit": 40}

    def test_reports_active_node_before_it_finishes_and_keeps_graph_result(self):
        ready = threading.Event()
        release = threading.Event()

        class Reasoner:
            def investigate(self, case, evidence, metrics, round_number):
                ready.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release the node")
                return Investigation(hypotheses=[Hypothesis(id="H1", explanation="Lower margins")], searches=[
                    SearchRequest(query="margin guidance test-secret", reason="Check the filing"),
                ] if round_number == 0 else [])

        graph = build_graph(Reasoner(), LocalEvidenceStore(), max_rounds=1)
        live = LiveRun("load_case", secrets=["test-secret"])
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(live.invoke, graph, self.inputs, self.config)
            try:
                self.assertTrue(ready.wait(5))
                deadline = monotonic() + 4
                while monotonic() < deadline:
                    current = live.snapshot(0)["events"]
                    if current and current[-1]["node"] == "investigate":
                        break
                    sleep(.01)
                self.assertEqual((current[-1]["kind"], current[-1]["node"]), ("node_started", "investigate"))
                self.assertFalse(job.done())
            finally:
                release.set()
            result = job.result(timeout=5)
        self.assertEqual(result, graph.invoke(self.inputs, config=self.config))
        snapshot = live.snapshot(0)
        events = snapshot["events"]
        tools = [event for event in events if event["kind"].startswith("tool_")]
        self.assertEqual([event["kind"] for event in tools], ["tool_started", "tool_finished"])
        self.assertEqual({event["details"]["request_id"] for event in tools}, {"R1-Q1"})
        self.assertIn("[redacted]", tools[0]["details"]["query"])
        self.assertNotIn("test-secret", json.dumps(events))
        self.assertIn({"source": "retrieve", "target": "investigate", "conditional": True}, snapshot["graph"]["edges"])

    def test_failing_node_is_attributed_without_raw_error(self):
        class Reasoner:
            def investigate(self, *args):
                raise RuntimeError("private error payload")

        graph = build_graph(Reasoner(), LocalEvidenceStore())
        live = LiveRun("discover_case")
        with self.assertRaises(RuntimeError):
            live.invoke(graph, self.inputs, self.config)
        last = live.snapshot(0)["events"][-1]
        self.assertEqual((last["kind"], last["node"]), ("node_failed", "investigate"))
        self.assertIn(last["details"]["error_type"], {"TaskError", "RuntimeError"})
        self.assertNotIn("private error payload", json.dumps(last))

    def test_local_dashboard_cursor_and_terminal_close(self):
        live = LiveRun("discover_case")
        live.emit("run_started")
        live.emit("node_started", "discover_case")
        handler = _dashboard_handler(live, files("maia").joinpath("live_dashboard.html").read_bytes())

        def request(method, path, origin=None):
            # Exercise the real HTTP handlers without needing a bindable network in the test runner.
            head = f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:8000\r\n"
            if origin:
                head += f"Origin: {origin}\r\n"
            incoming = BytesIO((head + "\r\n").encode("ascii"))
            outgoing = bytearray()
            connection = SimpleNamespace(makefile=lambda *args: incoming, sendall=outgoing.extend)
            handler(connection, ("127.0.0.1", 8080), SimpleNamespace(server_port=8000))
            headers, body = bytes(outgoing).split(b"\r\n\r\n", 1)
            return int(headers.split(b" ", 2)[1]), body

        status, html = request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"/api/events", html)
        status, body = request("GET", "/api/events?after=1")
        self.assertEqual(status, 200)
        snapshot = json.loads(body)
        self.assertEqual([event["id"] for event in snapshot["events"]], [2])
        self.assertEqual(snapshot["status"], "running")
        self.assertEqual(request("POST", "/api/close", "http://127.0.0.1:8000")[0], 409)
        live.emit("run_finished", details={"status": "no_matching_event"})
        self.assertEqual(request("POST", "/api/close")[0], 403)
        self.assertEqual(request("POST", "/api/close", "http://127.0.0.1:8000")[0], 204)
        self.assertTrue(live.closed.is_set())

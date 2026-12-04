"""Local browser view of an investigation's live execution events."""

import json
import threading
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from math import isfinite
from time import perf_counter, time
from urllib.parse import parse_qs, urlsplit


class LiveRun:
    def __init__(self, first_node, *, secrets=()):
        self.started_at = time()
        self.finished_at = None
        self.status = "running"
        self.closed = threading.Event()
        self._lock = threading.Lock()
        self._events = []
        self._first_node = first_node
        self._graph = self._topology()
        self._secrets = tuple(secret for secret in secrets if secret)

    def _topology(self, nodes=(), edges=()):
        entry = nodes[0] if nodes else "write_report"
        return {"nodes": [self._first_node, *nodes, "write_report"],
                "edges": [{"source": self._first_node, "target": entry, "conditional": False}, *edges]}

    def set_graph(self, graph):
        topology = graph.get_graph()
        entry = next(edge.target for edge in topology.edges if edge.source == "__start__")
        edges = [{"source": edge.source, "target": "write_report" if edge.target == "__end__" else edge.target,
                  "conditional": edge.conditional} for edge in topology.edges if edge.source != "__start__"]
        connected = {edge[side] for edge in edges for side in ("source", "target")}
        nodes = [entry, *(node for node in topology.nodes if node != entry and node in connected)]
        with self._lock:
            self._graph = self._topology(nodes, edges)

    def set_topology(self, nodes, edges):
        with self._lock:
            self._graph = {"nodes": nodes, "edges": [{"source": source, "target": target, "conditional": False}
                                                    for source, target in edges]}

    def _redact(self, value):
        if isinstance(value, float) and not isfinite(value):
            return None
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[redacted]")
            return value
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        if isinstance(value, dict):
            return {key: self._redact(item) for key, item in value.items()}
        return value

    def emit(self, kind, node="", *, label=None, details=None):
        with self._lock:
            timestamp = time()
            self._events.append({"id": len(self._events) + 1, "ts": timestamp, "kind": kind, "node": node,
                                 "label": label, "details": self._redact(details or {})})
            if kind in {"run_finished", "run_failed"}:
                self.status = "succeeded" if kind == "run_finished" else "failed"
                self.finished_at = timestamp

    def snapshot(self, after):
        with self._lock:
            return {"events": self._events[after:], "status": self.status, "started_at": self.started_at,
                    "finished_at": self.finished_at, "graph": self._graph}

    @contextmanager
    def step(self, node, **details):
        start = perf_counter()
        self.emit("node_started", node, details=details)
        result = {}
        try:
            yield result
        except (Exception, KeyboardInterrupt) as exc:
            self.emit("node_failed", node, details={**details, "duration": perf_counter() - start,
                                                    "error_type": type(exc).__name__})
            raise
        else:
            self.emit("node_finished", node, details={**details, **result, "duration": perf_counter() - start})

    def invoke(self, graph, inputs, config):
        self.set_graph(graph)
        active = {}
        result = inputs
        try:
            for mode, data in graph.stream(inputs, config=config, stream_mode=["values", "tasks", "custom"]):
                if mode == "values":
                    result = data
                elif mode == "custom":
                    self.emit(**data)
                elif "input" in data:
                    node = data["name"]
                    round_number = data["input"].get("round", 0) + (node == "retrieve")
                    details = {"round": round_number}
                    active[data["id"]] = (node, perf_counter(), details)
                    self.emit("node_started", node, details=details)
                else:
                    node, start, details = active.pop(data["id"])
                    details["duration"] = perf_counter() - start
                    if error := data.get("error"):
                        details["error_type"] = type(error).__name__ if isinstance(error, BaseException) else "TaskError"
                        self.emit("node_failed", node, details=details)
                    else:
                        self.emit("node_finished", node, details={**details, **_node_result(node, data["result"])})
        except (Exception, KeyboardInterrupt) as exc:
            for node, start, details in active.values():
                self.emit("node_failed", node, details={**details, "duration": perf_counter() - start,
                                                        "error_type": type(exc).__name__})
            raise
        return result


def _node_result(node, update):
    details = {}
    if "metrics" in update:
        metrics = update["metrics"]
        details.update({key: metrics[key] for key in ("stock_return", "benchmark_return", "price_declined")})
    if "evidence" in update:
        details["evidence_count"] = len(update["evidence"])
    if "new_evidence_ids" in update and node == "retrieve":
        details["new_evidence_ids"] = update["new_evidence_ids"]
        step = update["trace"][-1]
        details["search_count"] = len(step["search_results"])
        if step["search_results"]:
            decision = step["search_results"][0].get("routing_decision")
            if decision:
                details["routing_policy"] = decision.get("policy")
    if "investigation" in update:
        investigation = update["investigation"]
        details["hypotheses"] = [{"id": h.id, "explanation": h.explanation[:400],
                                  "support_test": h.support_test, "weaken_test": h.weaken_test}
                                 for h in investigation.hypotheses]
        details["planned_tools"] = [request.tool for request in investigation.searches]
        step = update.get("trace", [{}])[-1]
        if node in {"investigate", "countercheck"}:
            details["added_hypothesis_ids"] = step.get("added_hypothesis_ids", [])
            details["retired_hypothesis_ids"] = step.get("retired_hypothesis_ids", [])
            details["issue_count"] = len(step.get("issues", []))
            details["test_results"] = [{"id": row["id"], "result": row["result"]}
                                       for row in step.get("assessed_searches", [])]
    if "earnings" in update:
        details["checks"] = [{"metric": row["metric"], "status": row["status"]}
                             for row in update["earnings"]["checks"]]
    if "audit" in update:
        details["issue_count"] = len(update["audit"]["issues"])
    if "conclusion" in update:
        conclusion = update["conclusion"]
        details.update(conclusion=conclusion.status, hypothesis_id=conclusion.hypothesis_id,
                       evidence_ids=conclusion.evidence_ids, summary=conclusion.summary)
    return details


def _dashboard_handler(run, page):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _host_allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def _send(self, status, body=b"", content_type="text/plain; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            if body:
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_GET(self):
            if not self._host_allowed():
                self._send(403)
                return
            target = urlsplit(self.path)
            if target.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif target.path == "/api/events":
                try:
                    after = max(0, int(parse_qs(target.query).get("after", ["0"])[0]))
                except ValueError:
                    self._send(400)
                    return
                body = json.dumps(run.snapshot(after), ensure_ascii=False, allow_nan=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            else:
                self._send(404)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if not self._host_allowed() or self.headers.get("Origin") != origin:
                self._send(403)
            elif self.path != "/api/close":
                self._send(404)
            elif not run.finished_at:
                self._send(409)
            else:
                self._send(204)
                run.closed.set()

    return Handler


@contextmanager
def serve_dashboard(run):
    page = files("maia").joinpath("live_dashboard.html").read_bytes()
    with ThreadingHTTPServer(("127.0.0.1", 0), _dashboard_handler(run, page)) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def show_dashboard(url):
    print(f"Live dashboard: {url}", flush=True)
    # Browsers that open a new process may block the opener until that process exits.
    def open_tab():
        try:
            webbrowser.open(url, new=2)
        except (OSError, webbrowser.Error):
            pass  # The printed URL is also usable directly.

    threading.Thread(target=open_tab, daemon=True).start()

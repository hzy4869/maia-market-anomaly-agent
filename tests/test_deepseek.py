import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

from maia.cli import main
from maia.models import PlannedInvestigation, SearchRequest
from maia.reasoning import DeepSeekReasoner


class DeepSeekIntegrationTests(unittest.TestCase):
    def test_schema_failure_retries_with_field_feedback(self):
        def reply(data):
            return SimpleNamespace(usage=None, choices=[
                SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(data)))
            ])

        reasoner = DeepSeekReasoner.__new__(DeepSeekReasoner)
        reasoner.model = "deepseek-flash"
        reasoner.usage = []
        create = Mock(side_effect=[reply({"searches": [{"tool": "invented", "query": "find evidence"}]}),
                                   reply({"searches": []})])
        reasoner.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result = reasoner._request_json("Return JSON.", {}, PlannedInvestigation, 200)
        self.assertEqual(result.searches, [])
        self.assertEqual(create.call_count, 2)
        self.assertIn("searches.0.tool", create.call_args.kwargs["messages"][0]["content"])

    def test_cli_uses_deepseek_for_investigation_countercheck_and_conclusion(self):
        requests = []
        tests = {"support_test": "Guidance was below a dated consensus.",
                 "weaken_test": "Guidance met or exceeded the dated consensus."}
        investigation = {"hypotheses": [
            {"id": "H1", "explanation": "Margin guidance needs checking.", **tests},
        ], "searches": [{"query": "margin guidance", "reason": "Check the forecast.",
                         "hypothesis_id": "H1", "test": "support"}]}
        reviewed = {"hypotheses": [
            {"id": "H1", "explanation": "Margin guidance was weaker.", "supporting_ids": ["E2"], **tests},
        ], "searches": []}
        proposal = {
            "id": "H2", "explanation": "Input costs contributed to the price decline.",
            "trigger_ids": ["E2"], "supporting_ids": ["E2"],
            "support_test": "Input cost increases explain the margin forecast revision.",
            "weaken_test": "Input costs were unchanged while margins fell.",
        }
        followup = {"query": "input cost breakdown", "reason": "Check the forecast assumptions.",
                    "hypothesis_id": "H2", "test": "support"}
        assessment = {"search_id": "R1-Q1", "result": "inconclusive", "evidence_ids": ["E2"],
                      "reason": "The filing gives guidance but no dated consensus."}
        revised = {**reviewed, "new_hypotheses": [proposal], "searches": [followup],
                   "test_assessments": [assessment]}
        final = {"hypotheses": reviewed["hypotheses"] + [{
            key: value for key, value in proposal.items() if key != "trigger_ids"
        }], "searches": [followup]}
        conclusion = {
            "status": "inconclusive", "hypothesis_id": "H2", "evidence_ids": ["E2"],
            "summary": "Management cited rising costs when lowering guidance, making input costs a useful lead. "
                       "Whether investors sold because of those costs remains uncertain.",
            "key_gap": "Dated market expectations for the margin forecast.",
        }
        attribution = {"candidates": [{
            "hypothesis_id": "H2", "mechanism": "Input cost pressure",
            "issuer_facts": [{"evidence_id": "E2", "quote": "citing input costs"}],
            "interpretation": conclusion["summary"], "key_gap": conclusion["key_gap"],
        }]}
        replies = iter(["  ", json.dumps(investigation), json.dumps(investigation),
                        json.dumps(revised), json.dumps(final), json.dumps(attribution)])

        def respond(request):
            self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "deepseek-flash")
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertEqual(body["thinking"], {"type": "disabled"})
            payload = json.loads(body["messages"][1]["content"])
            self.assertNotIn("E5", {e["id"] for e in payload["evidence"]})
            requests.append(payload)
            return httpx.Response(200, json={"choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": next(replies)},
            }]})

        def client(**kwargs):
            return OpenAI(http_client=http_client, **kwargs)

        fixture = Path(__file__).with_name("fixtures") / "earnings_case.json"
        with tempfile.TemporaryDirectory() as output, httpx.Client(
            transport=httpx.MockTransport(respond)
        ) as http_client, patch.dict("os.environ", {
            "DEEPSEEK_API_KEY": "test-key", "DEEPSEEK_MODEL": "",
        }), patch("maia.reasoning.OpenAI", side_effect=client), patch.object(
            sys, "argv", ["maia", str(fixture), "--output", output, "--max-rounds", "1"]
        ):
            main()
            state_file, = Path(output).glob("*/state.json")
            state = json.loads(state_file.read_text(encoding="utf-8"))
            report = state_file.with_name("report.md").read_text("utf-8")
            self.assertIn("Model: deepseek-flash", report)
            self.assertIn("New evidence that prompted it: E2", report)
            self.assertIn("H2: input cost breakdown", report)
            self.assertLess(report.index("## Conclusion"), report.index("## Candidate explanations"))
            self.assertIn("Best-supported hypothesis: H2", report)
            self.assertIn("Causal assessment: Inconclusive.", report)
            self.assertIn("## Attribution checks", report)
            self.assertIn(conclusion["key_gap"], report)
            for label in ("VALIDATE", "PLAN", "COUNTERCHECK", "SEARCH", "REASSESS", "REVIEW", "CONCLUDE"):
                self.assertIn(f"[{label}]", report)
            self.assertIn(tests["support_test"], report)
            self.assertIn("R1-Q1 · inconclusive", report)
            self.assertIn(assessment["reason"], report)

        self.assertEqual(len(requests), 6)
        self.assertEqual(requests[0], requests[1])
        self.assertNotIn("hypotheses", requests[1])
        self.assertIn("hypotheses", requests[2])
        self.assertIn("E2", requests[3]["revision"]["new_evidence_ids"])
        self.assertEqual(requests[3]["revision"]["previous_hypotheses"][0]["id"], "H1")
        self.assertEqual(requests[3]["revision"]["search_results"][0]["result"], "pending")
        self.assertEqual(requests[4]["revision"]["search_results"][0]["result"], "inconclusive")
        self.assertEqual(requests[4]["revision"]["hypothesis_origins"]["H2"]["trigger_ids"], ["E2"])
        self.assertEqual([h["id"] for h in requests[5]["hypotheses"]], ["H1", "H2"])
        self.assertEqual(state["config"]["mode"], "deepseek")
        self.assertEqual(state["investigation"]["hypotheses"][0]["supporting_ids"], ["E2"])
        self.assertEqual(state["hypothesis_origins"]["H2"]["trigger_ids"], ["E2"])
        self.assertEqual(state["search_results"][0]["condition"], tests["support_test"])
        self.assertEqual(state["search_results"][0]["assessment_ids"], ["E2"])
        self.assertEqual(state["audit"]["unexecuted_searches"], [SearchRequest(**followup).model_dump(mode="json")])
        self.assertEqual(state["conclusion"], conclusion)
        self.assertEqual(state["attribution"]["candidates"][0]["issuer_facts"], attribution["candidates"][0]["issuer_facts"])
        self.assertAlmostEqual(state["metrics"]["excess_return"], -0.03)
        self.assertIn("Excluded future evidence: E5", state["audit"]["issues"])
        self.assertEqual([step["node"] for step in state["trace"][-2:]], ["review", "conclude"])
        self.assertEqual(sum(step["node"] == "retrieve" for step in state["trace"]), 1)

import asyncio
import io
import json
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from mcp import Client, StdioServerParameters

from pattern_inspector.__main__ import main

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["pattern-inspector", *map(str, args)]):
        with redirect_stdout(out), redirect_stderr(err):
            code = main()
    return code, out.getvalue(), err.getvalue()


class CommandLine(unittest.TestCase):
    def test_export_refuses_overwrite_and_wrong_geometry(self):
        spec = EXAMPLES / "brief.json"
        with tempfile.TemporaryDirectory() as folder:
            src = pathlib.Path(folder) / "draft.json"
            dest = pathlib.Path(folder) / "output.svg"
            code, doc, _ = cli("draft", spec, EXAMPLES / "layout.json")
            self.assertEqual(code, 0)
            src.write_text(doc)
            self.assertEqual(cli("measure", src)[0], 0)
            self.assertEqual(cli("validate", src, spec)[0], 0)
            self.assertEqual(cli("export", src, spec, src)[0], 2)
            self.assertEqual(src.read_text(), doc)
            broken = json.loads(doc)
            for n in broken["pieces"][0]["outline"][-2:]:
                n["p"][1] += 1
            src.write_text(json.dumps(broken))
            self.assertEqual(cli("export", src, spec, dest)[0], 1)
            self.assertFalse(dest.exists())
            scene = pathlib.Path(folder) / "drape"
            self.assertEqual(cli("simulate", src, spec, scene)[0], 1)
            self.assertFalse(scene.exists())
            self.assertEqual(cli("simulate", src, spec, folder)[0], 2)
            src.write_text(doc)
            self.assertEqual(cli("export", src, spec, dest)[0], 0)
            self.assertIn("<svg", dest.read_text(encoding="utf-8"))

    def test_invalid_json(self):
        code, _, _ = cli("measure", EXAMPLES / "brief.json")
        self.assertEqual(code, 2)


class Transport(unittest.TestCase):
    def test_stdio(self):
        asyncio.run(self._check_server())

    async def _check_server(self):
        endpoint = StdioServerParameters(command=sys.executable, args=["-m", "pattern_inspector"])
        async with Client(endpoint, read_timeout_seconds=15) as client:
            listing = await client.list_tools()
            self.assertEqual({t.name for t in listing.tools}, {
                "draft_pattern", "measure_pattern", "validate_pattern",
                "export_pattern", "check_mesh_transfer", "simulate_pattern",
            })
            spec = json.loads((EXAMPLES / "brief.json").read_text())
            layout = json.loads((EXAMPLES / "layout.json").read_text())
            result = await client.call_tool("draft_pattern", {"spec": spec, "layout": layout})
            self.assertFalse(result.is_error)
            pattern = result.structured_content
            data = {"pattern": pattern, "spec": spec}
            measures = await client.call_tool("measure_pattern", {"pattern": pattern})
            self.assertEqual(measures.structured_content["hip"], 102)
            report = await client.call_tool("validate_pattern", data)
            self.assertTrue(report.structured_content["passed"])
            simulation = await client.call_tool("simulate_pattern", {
                **data, "settings": {"step_mm": 24}
            })
            self.assertFalse(simulation.is_error)
            self.assertEqual(simulation.structured_content["status"], "simulated")
            self.assertEqual(simulation.content[1].mime_type, "image/png")
            good = await client.call_tool("export_pattern", data)
            self.assertIn("<svg", good.structured_content["svg"])
            for p in pattern["pieces"]:
                for node in p["outline"][-3:-1]:
                    node["p"][0] += 6
            blocked = await client.call_tool("simulate_pattern", data)
            self.assertEqual(blocked.structured_content["status"], "blocked_2d")
            self.assertEqual([c.type for c in blocked.content], ["text"])
            bad = await client.call_tool("export_pattern", data)
            self.assertFalse(bad.structured_content["report"]["passed"])
            self.assertIsNone(bad.structured_content.get("svg"))
            invalid = await client.call_tool("validate_pattern", {**data, "spec": {**spec, "unit": "in"}})
            self.assertTrue(invalid.is_error)
            tri = [[0, 0], [10, 0], [0, 10]]
            mesh = await client.call_tool("check_mesh_transfer", {
                "outline_mm": tri,
                "mesh": {"points_mm": tri, "faces": [[0, 1, 2]]},
            })
            self.assertTrue(mesh.structured_content["passed"])

    def test_streamable_http(self):
        asyncio.run(self._check_http())

    async def _check_http(self):
        import httpx2

        from pattern_inspector.server import server

        app = server.streamable_http_app(stateless_http=True, json_response=True)
        async with app.router.lifespan_context(app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://127.0.0.1:8765",
                headers={"accept": "application/json, text/event-stream"},
            ) as client:
                init = await client.post("/mcp", json={
                    "jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25", "capabilities": {},
                        "clientInfo": {"name": "pattern-inspector-test", "version": "1"},
                    },
                })
                self.assertEqual(init.status_code, 200)
                self.assertIn("tools", init.json()["result"]["capabilities"])
                result = await client.post("/mcp", json={
                    "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
                })
                self.assertEqual(result.status_code, 200)
                self.assertIn("validate_pattern", {t["name"] for t in result.json()["result"]["tools"]})

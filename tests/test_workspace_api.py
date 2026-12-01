import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from backworker import backend_worker


def request_for(user_id=7):
    return SimpleNamespace(state=SimpleNamespace(user={"id": user_id, "role": "user", "username": "tester"}))


class WorkspaceApiTests(unittest.TestCase):
    def test_routes_are_exposed_after_frontend_route_filtering(self):
        methods_by_path = {
            (getattr(route, "path", ""), method)
            for route in backend_worker.app.router.routes
            for method in (getattr(route, "methods", None) or set())
        }
        self.assertIn(("/workspaces", "GET"), methods_by_path)
        self.assertIn(("/workspaces/{workspace_id}", "PUT"), methods_by_path)
        self.assertIn(("/workspaces/{workspace_id}", "DELETE"), methods_by_path)
        self.assertIn(("/jobs/{job_id}/restore", "GET"), methods_by_path)

    def test_job_result_kind_detects_each_calculation_type(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)

            def write(name, relative, payload):
                path = root / name / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload), encoding="utf-8")
                return str(root / name)

            self.assertEqual(
                backend_worker._job_result_kind(write("two_d", "response_Analyse2DTLRD.json", {"ok": True}))[:2],
                ("2d", "Analyse2DTLRD"),
            )
            self.assertEqual(
                backend_worker._job_result_kind(write("noise", "response_AnalyseEnvironmentNoise.json", {"ok": True}))[0],
                "noise",
            )
            self.assertEqual(
                backend_worker._job_result_kind(write("signal", "signal_transmission/signal_transmission_result.json", {"job_id": "abc"}))[0],
                "signal",
            )
            self.assertEqual(
                backend_worker._job_result_kind(write("stream", "continuous/manifest.json", {"job_id": "abc"}))[0],
                "signal_stream",
            )

    def test_save_scopes_workspace_to_current_user_and_owned_jobs(self):
        stored = {
            "workspace_id": "workspace-a",
            "label": "南海工作区",
            "snapshot": {"globeSelection": {"west": 115, "east": 117, "south": 15, "north": 17}},
            "job_ids": ["abc123"],
        }
        with (
            patch.object(backend_worker, "_job_access_allowed", return_value=True),
            patch.object(backend_worker.auth_database, "upsert_workspace", return_value=stored) as upsert,
        ):
            result = backend_worker.save_user_workspace(
                "workspace-a",
                {"label": "南海工作区", "snapshot": stored["snapshot"], "job_ids": ["abc123"]},
                request_for(7),
            )
        self.assertEqual(result["workspace"]["workspace_id"], "workspace-a")
        self.assertEqual(upsert.call_args.args[0], 7)
        self.assertEqual(upsert.call_args.args[4], ["abc123"])

    def test_save_rejects_a_job_owned_by_another_user(self):
        with patch.object(backend_worker, "_job_access_allowed", return_value=False):
            with self.assertRaises(HTTPException) as raised:
                backend_worker.save_user_workspace(
                    "workspace-a",
                    {"snapshot": {}, "job_ids": ["abc123"]},
                    request_for(7),
                )
        self.assertEqual(raised.exception.status_code, 400)

    def test_delete_never_targets_another_users_workspace(self):
        with patch.object(backend_worker.auth_database, "delete_workspace", return_value=True) as delete:
            result = backend_worker.delete_user_workspace("workspace-a", request_for(12))
        self.assertTrue(result["ok"])
        delete.assert_called_once_with(12, "workspace-a")


if __name__ == "__main__":
    unittest.main()


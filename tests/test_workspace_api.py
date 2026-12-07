import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from backworker import auth_config, auth_context, backend_worker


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


class AuthDisabledTests(unittest.TestCase):
    def test_enabled_parses_boolean_and_string_values(self):
        for value in (False, "false", "0", "no", "off"):
            with self.subTest(value=value), patch.object(auth_config, "settings", return_value={"enabled": value}):
                self.assertFalse(auth_config.enabled())

        for value in (True, "true", "1", "yes", "on"):
            with self.subTest(value=value), patch.object(auth_config, "settings", return_value={"enabled": value}):
                self.assertTrue(auth_config.enabled())

    def test_job_registration_does_not_touch_database_when_disabled(self):
        with (
            patch.object(auth_context.auth_config, "enabled", return_value=False),
            patch.object(auth_context.auth_database, "register_job") as register,
            patch.object(auth_context.auth_database, "set_job_status") as update,
        ):
            auth_context.register_job("job-1", "Analyse3DTLRD", "completed")

        register.assert_not_called()
        update.assert_not_called()

    def test_job_access_is_open_without_database_when_auth_is_disabled(self):
        with (
            patch.object(backend_worker.auth_config, "enabled", return_value=False),
            patch.object(backend_worker.auth_database, "job_owner") as owner,
        ):
            self.assertTrue(backend_worker._job_access_allowed(None, "job-1"))

        owner.assert_not_called()

    def test_lifespan_skips_database_initialization_when_disabled(self):
        async def run_lifespan():
            with (
                patch.object(backend_worker.auth_config, "enabled", return_value=False),
                patch.object(backend_worker.auth_database, "initialize") as initialize,
                patch.object(backend_worker, "_reconcile_orphaned_jobs"),
            ):
                async with backend_worker.lifespan(backend_worker.app):
                    pass
                initialize.assert_not_called()

        asyncio.run(run_lifespan())


if __name__ == "__main__":
    unittest.main()


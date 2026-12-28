import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from data_backup import backup, restore
from providers import OpenAIProvider, Profile, ProviderConfig, ToolAdapter
from web_server import make_web_server


PLAN = {"kind": "chatgpt", "model": "auto"}


class CatalogConfigTests(unittest.TestCase):
    def test_existing_local_and_chatgpt_configs_default_to_standard(self):
        for raw in ({}, {"mode": "hybrid", "tools": PLAN}):
            with self.subTest(raw=raw):
                self.assertEqual(ProviderConfig.parse(raw).public().get("catalog_mode"), "standard")

    def test_rejects_nonstandard_mode_without_chatgpt_tools(self):
        for tools in ({"kind": "gemma"}, {"kind": "local", "model": "m", "endpoint": "http://llm"},
                      {"kind": "api", "model": "m", "endpoint": "https://example.test"}):
            for catalog_mode in ("fallback", "always"):
                with self.subTest(tools=tools["kind"], catalog_mode=catalog_mode):
                    with self.assertRaises(ValueError):
                        ProviderConfig.parse({"mode": "hybrid", "tools": tools, "chat": PLAN,
                                              "catalog_mode": catalog_mode})

    def test_chatgpt_rejects_unknown_catalog_modes(self):
        for invalid in (None, True, "", "adaptive", []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ProviderConfig.parse({"mode": "hybrid", "tools": PLAN, "catalog_mode": invalid})

    def test_opt_in_survives_backup_and_restore(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source, destination = root / "source", root / "destination"
            source.mkdir()
            destination.mkdir()
            (source / "providers.json").write_text(json.dumps({
                "mode": "hybrid", "tools": PLAN, "catalog_mode": "always",
            }))
            archive = root / "settings.zip"
            backup(source, archive)
            restore(destination, archive)
            saved = ProviderConfig.load(destination / "providers.json")
            self.assertEqual(saved.public().get("catalog_mode"), "always")


class CatalogWebSettingsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "providers.json"
        state = SimpleNamespace(provider_path=self.path, chatgpt_plan=object(),
                                session_ttl=900, session_turns=12,
                                recognizer=ToolAdapter(OpenAIProvider(Profile(kind="api", model="test",
                                                                            endpoint="https://example.test"))),
                                overrides=SimpleNamespace(max_tokens=None, system_prompt=None, user_prompt=None),
                                overrides_path=None)
        fixture = Path(__file__).parents[1] / "src/benchmark.yaml"
        self.client = make_web_server(state, fixture, admin_token="").test_client()
        self.client.environ_base["HTTP_X_ADMIN_CSRF"] = self.client.get("/settings/providers").headers["X-Admin-CSRF"]

    def settings(self):
        return self.client.get("/settings/providers").get_json()

    def test_catalog_mode_saves_and_reloads_for_chatgpt_tools(self):
        for choice in ("fallback", "always", "standard"):
            with self.subTest(choice=choice):
                data = self.settings()
                data["config"].update(mode="hybrid", tools=PLAN.copy(), catalog_mode=choice)
                saved = self.client.post("/settings/providers", json=data)
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(self.settings()["config"].get("catalog_mode"), choice)
                self.assertEqual(json.loads(self.path.read_text()).get("catalog_mode"), choice)

    def test_older_client_preserves_opt_in_after_changing_chatgpt_model(self):
        self.path.write_text(json.dumps({"mode": "hybrid", "tools": PLAN, "catalog_mode": "fallback"}))
        data = self.settings()
        data["config"].pop("catalog_mode", None)
        data["config"]["tools"]["model"] = "another-model"
        saved = self.client.post("/settings/providers", json=data)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.settings()["config"].get("catalog_mode"), "fallback")

    def test_older_client_discards_opt_in_when_leaving_chatgpt_tools(self):
        self.path.write_text(json.dumps({"mode": "hybrid", "tools": PLAN, "catalog_mode": "always"}))
        data = self.settings()
        data["config"].pop("catalog_mode", None)
        data["config"].update(mode="local", tools={"kind": "gemma"})
        saved = self.client.post("/settings/providers", json=data)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.settings()["config"].get("catalog_mode"), "standard")

    def test_page_offers_all_catalog_choices(self):
        page = self.client.get("/settings")
        self.assertEqual(page.status_code, 200)
        picker = re.search(r'<select id="catalog-mode"[^>]*>(.*?)</select>', page.get_data(as_text=True), re.S)
        self.assertIsNotNone(picker)
        self.assertEqual(re.findall(r'<option value="([^"]+)"', picker[1]), ["standard", "fallback", "always"])

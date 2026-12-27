import unittest
from providers import ProviderConfig, route_request, OpenAIProvider, ProviderError

class ProviderTests(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(route_request("Perché il cielo è blu?"), "chat")
        for text in ("Accendi alluce di studio", "Come accendo la luce?", "Spegni sconosciuto", "mettila al 30%"):
            self.assertEqual(route_request(text), "tool")
        self.assertEqual(route_request("blorb"), "tool")

    def test_modes(self):
        self.assertEqual(ProviderConfig().mode, "local")
        with self.assertRaises(ValueError):
            ProviderConfig.parse({"mode": "api"})
        cfg = ProviderConfig.parse({"mode": "api", "tools": {"kind": "api", "model": "m", "endpoint": "https://example.com/v1"}, "chat": {"kind": "api", "model": "m", "endpoint": "https://example.com/v1"}})
        self.assertEqual(cfg.tools.kind, "api")

    def test_chat_has_no_tools(self):
        seen = []
        p = OpenAIProvider(ProviderConfig.parse({"mode":"hybrid", "chat":{"kind":"api","model":"m","endpoint":"https://example.com/v1"}}).chat, transport=lambda *a: seen.append(a) or {"choices":[{"message":{"content":"ok"}}]})
        self.assertEqual(p.chat("ciao", []), "ok")
        self.assertNotIn("tools", seen[0][1])
        self.assertEqual(seen[0][1]["max_tokens"], 1024)
        self.assertIn("sintetico", seen[0][1]["messages"][0]["content"])

    def test_malformed(self):
        cfg = ProviderConfig.parse({"mode":"hybrid", "chat":{"kind":"api","model":"m","endpoint":"https://example.com/v1"}})
        p = OpenAIProvider(cfg.chat, transport=lambda *a: {})
        with self.assertRaises(ProviderError):
            p.chat("ciao", [])


class ConfigurationTests(unittest.TestCase):
    def test_api_startup_does_not_construct_gemma(self):
        import subprocess, sys
        script = """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('llama_cpp', 'huggingface_hub'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from app import make_recognizer
from providers import ProviderConfig
from unittest.mock import patch
cfg = ProviderConfig.parse({'mode':'api','tools':{'kind':'api','model':'m','endpoint':'https://example.com/v1'},'chat':{'kind':'api','model':'m','endpoint':'https://example.com/v1'}})
with patch('app.Gemma4Recognizer', side_effect=AssertionError):
    rec = make_recognizer(None, cfg, None, '', '', None)
    rec.load([])
assert 'llama_cpp' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_config_persistence_and_secrets(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import stat
        with TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            cfg = ProviderConfig.parse({"mode": "hybrid", "chat": {
                "kind": "api", "model": "m", "endpoint": "https://example.com/v1",
                "api_key": "secret-value"}})
            cfg.save(path)
            self.assertEqual(ProviderConfig.load(path), cfg)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertNotIn("secret-value", str(cfg.public()))
            self.assertNotIn("secret-value", repr(cfg))

    def test_endpoint_validation(self):
        from providers import endpoint_url
        for url in ("http://example.com/v1", "https://user:pass@example.com/v1",
                    "https://example.com/v1?key=x", "file:///tmp/x"):
            with self.assertRaises(ValueError):
                endpoint_url(url, "api")
        with self.assertRaises(ValueError):
            endpoint_url("https://example.com/v1", "local")
        self.assertEqual(endpoint_url("http://127.0.0.1:8000/v1/", "local"),
                         "http://127.0.0.1:8000/v1")

    def test_tool_schema_is_narrowed_and_response_parsed(self):
        from providers import Profile
        seen = []
        p = OpenAIProvider(Profile(kind="api", model="m", endpoint="https://example.com/v1"),
                           transport=lambda _, body: seen.append(body) or {"choices": [{"message": {
                               "tool_calls": [{"function": {"name": "light", "arguments": '{"target":"Studio"}'}}]}}]})
        p.reload([{"type":"function", "function":{"name":"light","parameters":{"properties":{
            "target":{"enum":["Studio","Cucina"]}}}}}])
        calls, _ = p.get_tool_calls_with_history("accendi Studio", "it", [])
        self.assertEqual(calls, [("light", {"target":"Studio"})])
        self.assertNotIn("Cucina", str(seen))
        self.assertIn("Studio", str(seen))
        self.assertIn("tool_calls", seen[0]["messages"][0]["content"])
        self.assertEqual(seen[0]["max_tokens"], 512)
        self.assertIn("validata", seen[0]["messages"][0]["content"])

    def test_bad_tool_response_and_redaction(self):
        from providers import Profile, protect_secrets
        protect_secrets(["ha-credential-123"])
        seen = []
        p = OpenAIProvider(Profile(kind="api", model="m", endpoint="https://example.com/v1",
                                   api_key="secret-key"),
                           transport=lambda _, body: seen.append(body) or {"choices":[{"message":{
                               "tool_calls":[{"function":{"name":"light","arguments":"not json"}}]}}]})
        with self.assertRaises(ProviderError):
            p.get_tool_calls_with_history("ha-credential-123 secret-key", "it", [])
        self.assertNotIn("ha-credential-123", str(seen))
        self.assertNotIn("secret-key", str(seen))

    def test_fallback_is_explicit(self):
        from providers import ChatRouter
        cfg = ProviderConfig.parse({"mode":"hybrid", "chat":{"kind":"api","model":"a","endpoint":"https://example.com/v1"},
          "chat_fallback":{"kind":"local","model":"b","endpoint":"http://localhost:8000/v1"}})
        class Backend:
            def __init__(self, profile):
                self.profile = profile
            def chat(self, *args):
                if self.profile.model == "a":
                    raise ProviderError("unavailable")
                return "fallback"
        self.assertEqual(ChatRouter(cfg, factory=Backend).chat("why", []), "fallback")

    def test_instruction_paths_and_selection(self):
        from instructions import Instructions, LIMIT
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            root = Path(d) / "instructions"
            inst = Instructions(root)
            inst.initialize()
            inst.write("AGENT", "general")
            inst.initialize()
            self.assertEqual(inst.read("AGENT"), "general")
            inst.write("music", "music guidance")
            self.assertIn("music guidance", inst.context("music please"))
            self.assertNotIn("music guidance", inst.context("hello"))
            with self.assertRaises(ValueError):
                inst.write("../escape", "bad")
            with self.assertRaises(ValueError):
                inst.write("music", "x" * (LIMIT + 1))
            (root / "skills" / "evil.md").symlink_to(root / "AGENT.md")
            with self.assertRaises(OSError):
                inst.read("evil")
            (root / "skills" / "link").symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                inst.read("link/AGENT")


class RoutingIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import asyncio
        from test_conversation import fixture
        from conversation import ConversationCoordinator
        from unittest.mock import Mock, patch
        async def inline(function, *args):
            return function(*args)
        self.thread_patch = patch("conversation.asyncio.to_thread", inline)
        self.thread_patch.start()
        self.state = fixture()
        self.state.chat_router = Mock()
        self.state.chat_router.chat.return_value = "Il cielo diffonde la luce."
        self.coordinator = ConversationCoordinator(self.state)
        self.running = True
        async def heartbeat():
            while self.running:
                await asyncio.sleep(.001)
        self.task = asyncio.create_task(heartbeat())

    async def asyncTearDown(self):
        self.running = False
        await self.task
        self.state.llama_executor.shutdown()
        self.thread_patch.stop()

    async def test_chat_command_clarification_cancel_and_session(self):
        r = await self.coordinator.handle("one", "Perché il cielo è blu?", "it")
        self.assertEqual(r.kind, "reply")
        self.state.hass.call_service.assert_not_called()
        r = await self.coordinator.handle("one", "accendi", "it")
        self.assertEqual(r.kind, "clarify")
        r = await self.coordinator.handle("one", "studio", "it")
        self.assertEqual(r.kind, "accepted")
        await self.coordinator.handle("one", "spegni", "it")
        r = await self.coordinator.handle("one", "annulla", "it")
        self.assertEqual(r.kind, "cancelled")
        r = await self.coordinator.handle("two", "ora mettila al 30%", "it")
        self.assertNotEqual(r.kind, "accepted")
        self.assertEqual(self.state.hass.call_service.await_count, 1)
        self.assertEqual(self.state.chat_router.chat.call_count, 1)

    async def test_unknown_domotic_and_remote_failure_never_chat_or_execute(self):
        for text in ("Accendi alluce di studio", "Perché non funziona la luce?",
                     "Come accendo il dispositivo?", "blorb"):
            await self.coordinator.handle("one", text, "it")
        self.state.chat_router.chat.assert_not_called()
        self.state.hass.call_service.assert_not_called()
        self.state.chat_router.chat.side_effect = ProviderError("unavailable")
        r = await self.coordinator.handle("one", "Perché il cielo è blu?", "it")
        self.assertEqual(r.kind, "error")

    async def test_remote_proposals_use_validator(self):
        from providers import Profile, OpenAIProvider, ToolAdapter
        p = OpenAIProvider(Profile(kind="api", model="m", endpoint="https://example.com/v1"),
                           transport=lambda *_: {"choices":[{"message":{"tool_calls":[
                               {"function":{"name":"light","arguments":'{"target":"Cucina"}'}}]}}]})
        adapter = ToolAdapter(p)
        adapter.load([])
        self.state.recognizer = adapter
        r = await self.coordinator.handle("one", "accendi studio", "it")
        self.assertNotEqual(r.kind, "accepted")
        self.state.hass.call_service.assert_not_called()


class SettingsTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from concurrent.futures import ThreadPoolExecutor
        from instructions import Instructions
        from providers import ToolAdapter, OpenAIProvider, Profile
        from web_server import make_web_server
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)
        self.state = SimpleNamespace(session_ttl=900, session_turns=12,
            provider_path=root / "providers.json", instructions=Instructions(root / "instructions"),
            recognizer=ToolAdapter(OpenAIProvider(Profile(kind="api", model="m", endpoint="https://example.com/v1"))),
            llama_executor=self.pool, overrides=SimpleNamespace(max_tokens=None, system_prompt=None, user_prompt=None),
            overrides_path=root / "overrides.yaml")
        self.client = make_web_server(self.state, Path(__file__).parents[1] / "src/benchmark.yaml").test_client()
        self.client.environ_base["HTTP_X_ADMIN_CSRF"] = (
            self.client.get("/status").headers["X-Admin-CSRF"])

    def test_history_settings_survive_old_clients_without_transferring_consent(self):
        response = self.client.get("/settings/providers").get_json()
        cfg = response["config"]
        cfg.update(mode="hybrid", extended_history=True, deepseek_home_context=True,
                   chat=dict(kind="api", model="m", endpoint="https://api.deepseek.com"))
        for changed in (False, False, True):
            if changed:
                cfg["chat"]["endpoint"] = "https://example.org"
            saved = self.client.post("/settings/providers", json={"config": cfg, "revision": response["revision"]})
            self.assertEqual(saved.status_code, 200)
            response = saved.get_json()
            self.assertEqual(response["config"]["deepseek_home_context"], not changed)
            self.assertTrue(response["config"]["extended_history"])
            cfg.pop("extended_history", None)
            cfg.pop("deepseek_home_context", None)
        page = self.client.get("/settings").get_data(as_text=True)
        self.assertIn("deepseek-home-context", page)
        self.assertIn("extended-history", page)

    def test_settings_save_mask_revision_and_explicit_test(self):
        from unittest.mock import patch
        response = self.client.get("/settings/providers").get_json()
        cfg = response["config"]
        cfg["mode"] = "hybrid"
        cfg["chat"] = {"kind":"api", "model":"m", "endpoint":"https://example.com/v1", "api_key":"secret-key"}
        body = {"config":cfg, "revision":response["revision"]}
        with patch("providers.http_transport", side_effect=AssertionError):
            saved = self.client.post("/settings/providers", json=body)
        self.assertEqual(saved.status_code, 200)
        self.assertNotIn("secret-key", saved.get_data(as_text=True))
        from providers import redact_content
        self.assertEqual(redact_content("secret-key"), "[redacted]")
        self.assertEqual(self.client.post("/settings/providers", json=body).status_code, 409)
        self.assertNotIn("secret-key", self.client.get("/settings").get_data(as_text=True))
        with patch("providers.OpenAIProvider.chat", return_value="OK") as call:
            self.assertEqual(self.client.post("/settings/providers/test", json={"role":"chat"}).status_code, 200)
            call.assert_called_once()

    def test_saved_local_choice_does_not_hide_still_active_cloud_speech(self):
        from stt import SttRuntime, SttConfig, SttProfile
        primary = SttProfile(kind="api", protocol="deepseek", endpoint="https://api.deepseek.com/v1",
                             api_key="fixture-live-key")
        self.state.stt_runtime = SttRuntime(SttConfig(primary))
        cfg = {"mode": "local", "stt": {"primary": {"kind": "wyoming", "endpoint": "tcp://whisper:10300"}}}
        ProviderConfig.parse(cfg).save(self.state.provider_path)
        data = self.client.get("/settings/providers").get_json()
        self.assertEqual(data["config"]["stt"]["primary"]["kind"], "wyoming")
        self.assertEqual(data["active_speech"]["primary"], "DeepSeek API")
        self.assertTrue(data["speech_restart_required"])
        self.assertNotIn("fixture-live-key", str(data))

    def test_missing_official_speech_key_is_reported_after_reload_and_before_probe(self):
        from unittest.mock import patch
        raw = {"mode": "hybrid", "stt": {"primary": {"kind": "api", "protocol": "deepseek",
                                                     "endpoint": "https://api.deepseek.com/v1/tools/asr"}}}
        ProviderConfig.parse(raw).save(self.state.provider_path)
        data = self.client.get("/settings/providers").get_json()
        self.assertEqual(data["missing_speech_keys"], ["primary"])
        with patch("aiohttp.ClientSession", side_effect=AssertionError("network opened")):
            reply = self.client.post("/settings/providers/test", json={"role": "stt_primary"})
        self.assertEqual(reply.status_code, 400)
        self.assertIn("key", reply.get_json()["error"].lower())

    def test_blank_mounted_key_cannot_turn_an_empty_chat_reply_into_text(self):
        from unittest.mock import patch
        import providers
        with patch.object(providers, "_SECRETS", set()):
            providers.protect_secrets(["   ", "valid-secret"])
            self.assertEqual(providers.redact_content("   "), "   ")
            self.assertEqual(providers.redact_content("valid-secret"), "[redacted]")
            self.assertEqual(providers._redact("a b", " "), "a b")

    def test_invalid_speech_key_is_not_displayed_as_saved_or_accepted_on_update(self):
        for key in ("   ", " padded"):
            with self.subTest(key=key):
                raw = {"mode": "hybrid", "stt": {"primary": {"kind": "api", "protocol": "deepseek",
                       "endpoint": "https://api.deepseek.com/v1", "api_key": key}}}
                ProviderConfig.parse(raw).save(self.state.provider_path)
                data = self.client.get("/settings/providers").get_json()
                self.assertEqual(data["missing_speech_keys"], ["primary"])
                self.assertFalse(data["config"]["stt"]["primary"]["has_key"])
                response = self.client.post("/settings/providers", json={"config": raw, "revision": data["revision"]})
                self.assertEqual(response.status_code, 400)

    def test_old_client_can_edit_chat_while_legacy_speech_key_needs_replacement(self):
        raw = {"mode": "hybrid", "stt": {
            "primary": {"kind": "wyoming", "endpoint": "tcp://whisper:10300"},
            "fallback": {"kind": "api", "protocol": "deepseek", "endpoint": "https://api.deepseek.com/v1",
                         "api_key": " padded"}}}
        saved = ProviderConfig.parse(raw)
        saved.save(self.state.provider_path)
        data = self.client.get("/settings/providers").get_json()
        data["config"].pop("stt")
        data["config"]["extended_history"] = True
        response = self.client.post("/settings/providers", json=data)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["config"]["extended_history"])
        self.assertEqual(response.get_json()["missing_speech_keys"], ["fallback"])
        self.assertEqual(ProviderConfig.load(self.state.provider_path).stt, saved.stt)

    def test_explicit_speech_key_removal_discards_unsubmitted_replacement(self):
        raw = {"mode": "hybrid", "stt": {"primary": {
            "kind": "api", "protocol": "deepseek", "endpoint": "https://api.deepseek.com/v1",
            "api_key": "old-credential"}}}
        ProviderConfig.parse(raw).save(self.state.provider_path)
        data = self.client.get("/settings/providers").get_json()
        data["config"]["stt"]["primary"].update(clear_key=True, api_key=" padded")
        response = self.client.post("/settings/providers", json=data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["missing_speech_keys"], ["primary"])
        self.assertEqual(ProviderConfig.load(self.state.provider_path).stt.primary.api_key, "")

    def test_instruction_edit_conflict_and_path(self):
        self.assertEqual(self.client.post("/settings/instructions", json={
            "name":"AGENT", "previous":"", "content":"hello"}).status_code, 200)
        self.assertEqual(self.client.post("/settings/instructions", json={
            "name":"AGENT", "previous":"", "content":"stale"}).status_code, 409)
        self.assertEqual(self.client.get("/settings/instructions?name=../escape").status_code, 400)
        self.assertEqual(self.client.post("/settings/instructions", data="bad").status_code, 400)


class StartupTests(unittest.TestCase):
    def test_application_startup_all_modes_with_fake_ha(self):
        import subprocess, sys
        script = r"""
import asyncio, sys, tempfile
from pathlib import Path
from unittest.mock import patch, AsyncMock, Mock
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('llama_cpp', 'huggingface_hub'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
import app
from hass_api import HomeAssistantInfo
from providers import ProviderConfig

async def run(root, mode):
    path = root / (mode + '.json')
    api = {'kind':'api','model':'m','endpoint':'https://example.com/v1'}
    config = ({'mode':'api','tools':api,'chat':api} if mode == 'api' else
              {'mode':'hybrid','chat':api} if mode == 'hybrid' else {})
    ProviderConfig.parse(config).save(path)
    info = HomeAssistantInfo(states={}, entities={}, areas={}, floors={})
    hass = Mock()
    hass.get_home_info = AsyncMock(return_value=info)
    hass.get_script_tools = AsyncMock(return_value=[])
    server = Mock()
    server.run = AsyncMock(return_value=None)
    gemma = Mock()
    with patch.object(app, 'HomeAssistant', return_value=hass), \
         patch.object(app, 'Gemma4Recognizer', return_value=gemma) as local, \
         patch.object(app.AsyncServer, 'from_uri', return_value=server), \
         patch.object(app, 'make_web_server'), patch.object(app, 'run_web_server'), \
         patch.object(sys, 'argv', ['app','--uri','tcp://localhost:1234','--hass-token','fake',
            '--llama-state',str(root/'state'), '--provider-config',str(path),
            '--instructions-dir',str(root/'instructions')]):
        await app.main()
        assert local.call_count == (0 if mode == 'api' else 1)
        if mode != 'api':
            gemma.load.assert_called_once()

with tempfile.TemporaryDirectory() as d:
    for mode in ('local', 'hybrid', 'api'):
        asyncio.run(run(Path(d), mode))
"""
        subprocess.run([sys.executable, "-c", script], check=True, timeout=15,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class TransportTests(unittest.TestCase):
    def test_timeout_and_redirect_fail_closed(self):
        from unittest.mock import patch, AsyncMock
        from providers import Profile, http_transport
        profile = Profile(kind="api", model="m", endpoint="https://example.com/v1", api_key="secret")
        with patch("providers._http_request", new=AsyncMock(side_effect=TimeoutError("secret"))):
            with self.assertRaisesRegex(ProviderError, "^Provider unavailable$"):
                http_transport(profile, {"messages":[]})

    def test_malformed_chat_tool_call_rejected(self):
        from providers import Profile
        p = OpenAIProvider(Profile(kind="api", model="m", endpoint="https://example.com/v1"),
                           transport=lambda *_: {"choices":[{"message":{
                               "content":"ok", "tool_calls":[{"function":{"name":"light"}}]}}]})
        with self.assertRaises(ProviderError):
            p.chat("hello", [])


class ReviewRegressionTests(unittest.TestCase):
    def test_generic_and_context(self):
        for text in ("Come si prepara un risotto?", "Dimmi una barzelletta", "Che tempo fa?"):
            self.assertEqual(route_request(text), "chat")
        self.assertEqual(route_request("E per 4 persone?", previous_chat=True), "chat")
        self.assertEqual(route_request("E per 4 persone?"), "tool")
        for text in ("Accendi alluce di studio", "Come si prepara la luce?",
                     "Dimmi lo stato del blorb", "E per 4 lampade?", "spegni sconosciuto"):
            self.assertEqual(route_request(text, previous_chat=True), "tool")

    def test_local_model_never_downloads_without_opt_in(self):
        from unittest.mock import patch
        from gemma4_recognizer import Gemma4Recognizer
        rec = Gemma4Recognizer(state_path="unused")
        with patch("gemma4_recognizer.hf_hub_download", side_effect=OSError("missing")) as download:
            with self.assertRaisesRegex(RuntimeError, "local model"):
                rec._create_llm(256)
        self.assertEqual(download.call_count, 1)
        self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_response_secrets_redacted(self):
        from providers import Profile, protect_secrets
        protect_secrets(["ha-secret-xyz"])
        p = OpenAIProvider(Profile(kind="api", model="m", endpoint="https://example.com/v1", api_key="api-secret-xyz"),
            transport=lambda *_: {"choices":[{"message":{"content":"api-secret-xyz ha-secret-xyz"}}]})
        self.assertNotIn("api-secret-xyz", p.chat("ciao", []))
        self.assertNotIn("ha-secret-xyz", p.chat("ciao", []))

    def test_fallback_requires_primary(self):
        with self.assertRaises(ValueError):
            ProviderConfig.parse({"mode":"hybrid", "chat_fallback":{
                "kind":"api", "model":"m", "endpoint":"https://example.com/v1"}})

    def test_bad_instructions_do_not_block(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from instructions import Instructions
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "AGENT.md").write_bytes(b"\xff")
            self.assertEqual(Instructions(root).context("accendi"), "")
            (root / "AGENT.md").write_bytes(b"x" * 9000)
            self.assertEqual(Instructions(root).context("accendi"), "")


class NetworkBoundaryTests(unittest.TestCase):
    def test_resolver_rejects_public_and_mixed_results(self):
        import asyncio, socket
        from unittest.mock import patch
        from providers import ProviderResolver
        def info(ip):
            return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 8000))
        async def resolve():
            task = asyncio.create_task(ProviderResolver(True).resolve("fake.local", 8000))
            while not task.done():
                await asyncio.sleep(.001)
            return await task
        for addresses, allowed in ((["192.168.1.3"], True), (["127.0.0.1"], True),
                                   (["8.8.8.8"], False), (["10.0.0.2", "8.8.8.8"], False),
                                   (["169.254.169.254"], False)):
            with patch("providers.socket.getaddrinfo", return_value=[info(ip) for ip in addresses]):
                if allowed:
                    self.assertTrue(asyncio.run(resolve()))
                else:
                    with self.assertRaises(OSError):
                        asyncio.run(resolve())

    def test_total_timeout_and_proxy_disabled(self):
        import asyncio, os, time
        from unittest.mock import patch, MagicMock, AsyncMock
        from providers import Profile, http_transport
        class SlowContent:
            async def iter_chunked(self, size):
                for _ in range(20):
                    await asyncio.sleep(.15)
                    yield b" "
        response = MagicMock()
        response.status = 200
        response.content = SlowContent()
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        session = MagicMock()
        session.post.return_value = response
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        profile = Profile(kind="local", model="m", endpoint="http://127.0.0.1:8000/v1", timeout=1)
        with patch.dict(os.environ, {"HTTP_PROXY":"http://127.0.0.1:1"}), \
             patch("providers.aiohttp.TCPConnector"), \
             patch("providers.aiohttp.ClientSession", return_value=session) as factory:
            start = time.monotonic()
            with self.assertRaises(ProviderError):
                http_transport(profile, {})
            elapsed = time.monotonic() - start
        self.assertGreater(elapsed, .7)
        self.assertLess(elapsed, 2.2)
        self.assertFalse(factory.call_args.kwargs["trust_env"])
        self.assertFalse(session.post.call_args.kwargs["allow_redirects"])


class FollowupTests(unittest.IsolatedAsyncioTestCase):
    async def test_followup_is_session_scoped_and_never_steals_home_command(self):
        import asyncio
        from unittest.mock import Mock, patch
        from test_conversation import fixture
        from conversation import ConversationCoordinator
        async def inline(function, *args):
            return function(*args)
        state = fixture()
        state.chat_router = Mock()
        state.chat_router.chat.return_value = "Una porzione."
        coordinator = ConversationCoordinator(state)
        running = True
        async def heartbeat():
            while running:
                await asyncio.sleep(.001)
        beat = asyncio.create_task(heartbeat())
        try:
            with patch("conversation.asyncio.to_thread", inline):
                result = await coordinator.handle("a", "Come si prepara un risotto?", "it")
                self.assertEqual(result.source, "chat")
                result = await coordinator.handle("a", "E per 4 persone?", "it")
                self.assertEqual(result.source, "chat")
                result = await coordinator.handle("b", "E per 4 persone?", "it")
                self.assertNotEqual(result.source, "chat")
                result = await coordinator.handle("a", "accendi studio", "it")
                self.assertEqual(result.kind, "accepted")
                await coordinator.handle("a", "spegni", "it")
                result = await coordinator.handle("a", "E per 4 persone?", "it")
                self.assertNotEqual(result.source, "chat")
                self.assertEqual(state.chat_router.chat.call_count, 2)
        finally:
            running = False
            await beat
            state.llama_executor.shutdown()

    def test_unknown_and_mixed_domotic_questions_stay_local(self):
        for text in ("blorb", "E il blorb?", "Dimmi una barzelletta e attiva blorb",
                     "Che tempo fa? Chiudi blorb", "E per 4 lampade?"):
            self.assertEqual(route_request(text, previous_chat=True), "tool")


class DownloadOptInTests(unittest.TestCase):
    def test_explicit_download_only(self):
        from unittest.mock import patch
        from gemma4_recognizer import Gemma4Recognizer
        rec = Gemma4Recognizer(state_path="unused")
        rec.allow_model_download = True
        with patch("gemma4_recognizer.hf_hub_download", side_effect=[OSError(), "/model"]) as download, \
             patch("gemma4_recognizer.Llama"):
            rec._create_llm(256)
        self.assertEqual([c.kwargs["local_files_only"] for c in download.call_args_list], [True, False])


class OpenQuestionTests(unittest.TestCase):
    def test_explicit_information_without_topic_whitelist(self):
        for text in ("Qual è la capitale della Francia?", "Qual è la capitale del Portogallo?",
                     "Chi è Einstein?",
                     "Come funziona un motore?", "Spiegami la relatività",
                     "Come si cucina un risotto?"):
            self.assertEqual(route_request(text), "chat", text)

    def test_contextual_followups(self):
        for text in ("E perché?", "Puoi approfondire?", "E quanto dura?", "Continua",
                     "E quanto dura il viaggio?", "Puoi approfondire la spiegazione?",
                     "E come funziona il motore?"):
            self.assertEqual(route_request(text, previous_chat=True), "chat", text)
            self.assertEqual(route_request(text), "tool", text)
        for text in ("Cucina", "E Studio?", "E il blorb?", "Accendi blorb",
                     "Puoi approfondire e accendere la luce?", "Come funziona il termostato?",
                     "Puoi approfondire e portala al trenta per cento?",
                     "Puoi approfondire e regola la luminosità?"):
            self.assertEqual(route_request(text, previous_chat=True), "tool", text)

    def test_huggingface_cache_miss_is_handled_offline(self):
        from huggingface_hub.errors import LocalEntryNotFoundError
        from gemma4_recognizer import Gemma4Recognizer
        from unittest.mock import patch
        self.assertTrue(issubclass(LocalEntryNotFoundError, OSError))
        with patch("gemma4_recognizer.hf_hub_download", side_effect=LocalEntryNotFoundError("missing")) as download:
            with self.assertRaisesRegex(RuntimeError, "local model"):
                Gemma4Recognizer(state_path="unused")._create_llm(256)
        self.assertEqual(download.call_count, 1)
        self.assertTrue(download.call_args.kwargs["local_files_only"])


class CookingAliasTests(unittest.IsolatedAsyncioTestCase):
    async def test_cooking_verb_is_not_area_alias(self):
        import asyncio
        from unittest.mock import Mock, patch
        from test_conversation import fixture
        from conversation import ConversationCoordinator
        async def inline(function, *args):
            return function(*args)
        state = fixture()
        state.tools["light"].name_map["area"] = {"Cucina": ["kitchen"]}
        state.chat_router = Mock()
        state.chat_router.chat.return_value = "Ricetta."
        coordinator = ConversationCoordinator(state)
        running = True
        async def heartbeat():
            while running:
                await asyncio.sleep(.001)
        beat = asyncio.create_task(heartbeat())
        try:
            with patch("conversation.asyncio.to_thread", inline):
                result = await coordinator.handle("a", "Come si cucina un risotto?", "it")
                self.assertEqual(result.source, "chat")
                result = await coordinator.handle("a", "Come si cucina un risotto in cucina?", "it")
                self.assertNotEqual(result.source, "chat")
                state.hass.call_service.assert_not_called()
        finally:
            running = False
            await beat
            state.llama_executor.shutdown()

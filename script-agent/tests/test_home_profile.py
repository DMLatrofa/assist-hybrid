import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock

from flask import Flask

from conversation import ConversationCoordinator
from hass_api import HomeAssistantInfo
from models import State, Entity
import home_profile as hp
import home_web
import data_backup
import vosk_shadow


def fixture():
    info = HomeAssistantInfo({}, {}, {}, {})
    names = {
        "light.desk": ["office", "studio"], "light.lamp": ["lampada", "lamp"],
        "climate.red": ["studio", "office"], "climate.blue": ["corridoio", "hall"],
        "sensor.t": ["office", "studio"], "script.fan": ["ventola", "fan"], "todo.list": ["spesa"]
    }
    for key in names:
        info.entities[key] = Entity(key, key, device_id=key, area_id="test")
        info.states[key] = State(key, "off", dict(supported_features=1, hvac_modes=["heat", "off"],
                   min_temp=7, max_temp=28, device_class="temperature", unit_of_measurement="°C",
                   supported_color_modes=["hs", "color_temp"]))
    info.states["sensor.t"].state = "20.5"
    state = SimpleNamespace(hass_info=info, hass=SimpleNamespace(get_home_info=AsyncMock(return_value=info),
                            call_service=AsyncMock()), tools={}, geometry=None,
                            configuration_revision=1, configuration_lock=threading.Lock(),
                            model_rebuilding=threading.Event())
    items = [dict(id=k, names=names[k], identity=hp.identity(row)) for k, row in hp.catalog(info).items()]
    body = dict(active=True, degrees=25, items=items)
    state.home_profile = hp.prepare(body, info)
    return state, body


class ProfileTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state, self.body = fixture()
        self.agent = ConversationCoordinator(self.state)
        self.call = self.state.hass.call_service

    async def say(self, text, lang="it", session="one", **kwargs):
        return await self.agent.handle(session, text, lang, **kwargs)

    async def test_radiator_hint_is_scoped_and_rechecked(self):
        for sid, answer, expected in (("confirm", "Sì.", 1), ("cancel", "No.", 0)):
            self.call.reset_mock()
            question = await self.agent.handle(sid, "Spende il termosicone dello studio.", "it")
            self.assertEqual(question.kind, "clarify")
            self.assertIn("spegnere il riscaldamento in studio", question.text)
            await self.agent.handle("unrelated", "sì", "it")
            self.call.assert_not_called()
            await self.agent.handle(sid, answer, "it")
            self.assertEqual(self.call.await_count, expected)
            if expected:
                self.assertEqual(self.call.await_args.kwargs["target"], {"entity_id": "climate.red"})
                self.assertEqual(self.call.await_args.kwargs["service_data"], {"hvac_mode": "off"})
        for sid, dry in (("preview", True), ("changed", False)):
            await self.agent.handle(sid, "Spendi il termosifone dallo studio", "it", dry_run=dry)
            if not dry:
                self.state.configuration_revision += 1
            await self.agent.handle(sid, "sì", "it")
        self.call.assert_not_called()

    async def test_confirmation_does_not_cross_microphones_or_outlive_exposure(self):
        for sid in ("microphone", "timeout", "exposure"):
            question = await self.agent.handle(sid, "Spendi il termosifone dallo studio", "it",
                                               origin=("desk",))
            self.assertEqual(question.kind, "clarify")
            if sid == "timeout":
                expired = self.agent.store.clock() + 61
                self.agent.store.clock = lambda: expired
            if sid == "exposure":
                self.state.hass_info.entities.pop("climate.red")
            origin = ("hall",) if sid == "microphone" else ("desk",)
            await self.agent.handle(sid, "sì", "it", origin=origin)
            self.call.assert_not_called()

    async def test_partial_audio_requests_confirmation_in_direct_mode(self):
        from stt import SttRuntime, SttConfig, SttProfile, AudioFormat
        from italian_stt import Disagreement
        from vosk_shadow import Observer
        predict = AsyncMock(return_value=dict(status="outside", text="bagno termosifone studio"))
        predict.commands = ["spegni termosifone studio"]
        engine = SimpleNamespace(try_decode=AsyncMock(return_value=Disagreement(
            ("Spendi il termosifone dallo studio.", ""))))
        runtime = self.state.stt_runtime = SttRuntime(SttConfig(SttProfile("wyoming")),
            provider=AsyncMock(), accelerator=engine, observer=Observer(predict), simple_enabled=True)
        text = await runtime.primary("voice", "token", b"ab"*32000, AudioFormat(), "it", "home",
                                     revision=self.state.configuration_revision)
        question = await self.agent.handle("home", text, "it", turn_id="voice", audio_token="token")
        self.assertIn("spegnere il riscaldamento in studio", question.text)
        self.call.assert_not_called()
        await self.agent.handle("home", "sì", "it")
        self.assertEqual(self.call.await_args.kwargs["target"], {"entity_id": "climate.red"})
        runtime.provider.assert_not_awaited()

    async def test_names_and_modes(self):
        plan = await self.say("Accendi studio e spegni termosifone corridoio")
        self.assertEqual(plan.targets, ("light.desk", "climate.blue"))
        self.assertEqual(self.call.await_count, 2)
        self.assertEqual(self.call.await_args.args, ("climate", "set_hvac_mode"))
        self.assertEqual(self.call.await_args.kwargs["service_data"], {"hvac_mode": "off"})
        self.assertIn("turn on office", vosk_shadow.vocabulary(self.state, "en"))
        self.assertNotIn("spegni cucina", vosk_shadow.vocabulary(self.state))
        self.assertIn("20.5", (await self.say("Quanti gradi ci sono in studio?")).text)
        self.assertEqual(self.call.await_count, 2)

    async def test_start_temperatures(self):
        self.state.home_profile["items"][3]["degrees"] = 22
        await self.say("Accendi i termosifoni di studio e corridoio")
        self.assertEqual([c.kwargs["service_data"]["temperature"] for c in self.call.await_args_list], [25, 22])
        self.state.hass_info.states["climate.red"].state = "heat"
        await self.say("Turn on heating in the office", "en")
        self.assertNotIn("temperature", self.call.await_args.kwargs["service_data"])
        await self.say("Set the office to 20 degrees", "en")
        self.assertEqual(self.call.await_args.kwargs["service_data"]["temperature"], 20)
        await self.say("Metti lo studio a 21 gradi")
        self.assertEqual(self.call.await_args.kwargs["service_data"]["temperature"], 21)

    async def test_fail_closed(self):
        for phrase in ("Spegni cucina", "Accendi studio e spegni cucina", "Non spegnere lo studio",
                       "Accendi termosifone studio e unknown", "Metti studio a 30 gradi",
                       "Spegnile tutte", "Spegni studio e accendi studio", "spegni studio hobby"):
            result = await self.say(phrase)
            self.assertNotEqual(result.kind, "action", phrase)
        await self.say("Accendi studio", expected_action=[])
        self.state.hass_info.states["light.desk"].state = "unavailable"
        await self.say("Spegni tutto")
        self.state.hass_info.entities.pop("light.desk")
        await self.say("Spegni studio")
        self.state.hass_info.entities["light.lamp"].device_id = "other"
        await self.say("Accendi lampada")
        self.call.assert_not_awaited()

    async def test_previews_and_scripts(self):
        plan = await self.agent.plan("one", "Luce studio magenta al 20%", "it")
        self.assertEqual(plan.preview[0]["data"], {"brightness_pct": 20, "hs_color": [300, 100]})
        await self.say("Turn on the office light", "en", dry_run=True)
        self.call.assert_not_awaited()
        await self.say("Run fan", "en", turn_id="same")
        await self.say("Run fan", "en", turn_id="same")
        self.assertEqual(self.call.await_count, 1)
        self.assertEqual(self.call.await_args.args, ("script", "turn_on"))
        self.assertEqual(self.call.await_args.kwargs["service_data"], {})
        self.assertEqual(self.call.await_args.kwargs["target"], {"entity_id": "script.fan"})

    async def test_listing_scoped(self):
        self.state.hass_info.states["light.desk"].state = "on"
        listing = await self.say("Che luci sono accese?")
        self.assertTrue(listing._listen_for_followup)
        self.state.hass_info.states["light.lamp"].state = "on"
        await self.say("Spegnile tutte", session="other")
        self.call.assert_not_awaited()
        await self.say("Spegni solo quella dello studio")
        self.assertEqual(self.call.await_args.kwargs["target"], {"entity_id": "light.desk"})
        await self.say("Spegnile tutte")
        self.assertEqual(self.call.await_count, 1)
        self.state.hass_info.states["climate.blue"].state = "heat"
        await self.say("Which radiators are on?", "en")
        await self.say("Turn them all off", "en")
        self.assertEqual(self.call.await_args.kwargs["target"], {"entity_id": "climate.blue"})

    async def test_shopping_and_groups(self):
        await self.say("Aggiungi pane alla lista della spesa")
        self.assertEqual(self.call.await_args.kwargs["target"], {"entity_id": "todo.list"})
        self.state.hass_info.states["light.desk"].attributes["entity_id"] = ["light.lamp"]
        await self.say("Spegni studio")
        self.assertEqual(self.call.await_count, 1)
        with self.assertRaises(ValueError):
            hp.prepare(self.body, self.state.hass_info)

    async def test_bilingual_draft(self):
        for phrase, language, key in (
            ("Set the office light to 20%", "en", "brightness_pct"),
            ("Light office magenta at 20%", "en", "hs_color"),
            ("Luce studio bianca", "it", "color_temp_kelvin"),
            ("Metti lo studio a 22 gradi", "it", "temperature")
        ):
            plan = await self.agent.plan("draft", phrase, language)
            self.assertEqual(plan.kind, "action", phrase)
            self.assertIn(key, plan.preview[0]["data"])
        self.call.assert_not_awaited()

    async def test_one_missing_room(self):
        self.assertEqual((await self.say("Spegni la luce")).kind, "clarify")
        await self.say("Lo studio", session="other")
        self.call.assert_not_awaited()
        self.assertEqual((await self.say("Lo studio")).targets, ("light.desk",))
        await self.say("Lo studio")
        self.assertEqual(self.call.await_count, 1)
        await self.say("Turn on the radiator", "en")
        await self.say("The office", "en")
        self.assertEqual(self.call.await_args.args, ("climate", "set_temperature"))
        await self.say("Spegni la luce")
        self.state.configuration_revision += 1
        await self.say("Studio")
        self.assertEqual(self.call.await_count, 2)

    async def test_config_changed_during_resolution(self):
        async def change():
            self.state.configuration_revision += 1
            return self.state.hass_info
        self.state.hass.get_home_info.side_effect = change
        await self.say("Spegni studio")
        self.call.assert_not_awaited()

    async def test_partial_dispatch(self):
        self.call.side_effect = [None, RuntimeError("private")]
        plan = await self.say("Spegni tutto")
        self.assertEqual(plan.kind, "error")
        self.assertNotIn("private", plan.text)
        self.assertEqual(self.call.await_count, 2)
        self.assertEqual(plan.results[-1]["status"], "unknown")


class ProfileWebTests(unittest.TestCase):
    def test_save_reload_and_preview(self):
        state, body = fixture()
        state.hass_info.entities.pop("script.fan")
        body["items"] = [i for i in body["items"] if i["id"] != "script.fan"]
        app = Flask(__name__)
        home_web.install(app, state)
        with tempfile.TemporaryDirectory() as work, app.test_client() as client:
            state.provider_path = Path(work) / "providers.json"
            body.update(revision=client.get("/house/config").json["revision"], text="Turn on office", language="en")
            self.assertEqual(client.post("/house/preview", json=body).json["preview"][0]["target"], "light.desk")
            state.hass.call_service.assert_not_awaited()
            self.assertEqual(client.post("/house/save", json=body).status_code, 400)
            body["confirm"] = True
            self.assertEqual(client.post("/house/save", json=body).status_code, 200)
            self.assertEqual(client.post("/house/save", json=body).status_code, 409)
            self.assertEqual(hp.load(Path(work) / hp.FILE), state.home_profile)
            self.assertFalse((Path(work) / hp.FILE).stat().st_mode & 0o077)

    def test_profile_backup(self):
        state, _ = fixture()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data, restored = root / "data", root / "restored"
            data.mkdir()
            restored.mkdir()
            hp.save(data / hp.FILE, state.home_profile)
            (data / "admin-token").write_text("test-only")
            data_backup.backup(data, root / "home.zip")
            data_backup.restore(restored, root / "home.zip")
            self.assertEqual(hp.load(restored / hp.FILE), state.home_profile)
            self.assertFalse((restored / "admin-token").exists())

    def test_invalid_profiles(self):
        state, body = fixture()
        for bad in (True, 36, "22", -1):
            with self.assertRaises(ValueError):
                hp.prepare(dict(body, degrees=bad), state.hass_info)
        body["items"][0]["names"] = ["lampada"]
        with self.assertRaises(ValueError):
            hp.prepare(body, state.hass_info)
        with self.assertRaises(ValueError):
            hp.validate(json.loads('{"active": false}'))

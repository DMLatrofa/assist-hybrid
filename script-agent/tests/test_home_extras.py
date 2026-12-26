import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

from hass_api import HomeAssistantInfo, ServiceDispatchError
from home_extras import (
    LED_ENTITY,
    SHOPPING_ENTITY,
    HomeExtra,
    execute_home_extra,
    home_extra_exposed,
    recognize_home_extra,
)
from models import Area, Entity, State


BATH_HUMIDITY = "sensor.termometro_bagno_humidity"
BATH_TEMPERATURE = "sensor.termometro_bagno_temperature"


def home_with(target, current="0", *, area=None, attrs=None, name=None, readback=()):
    exposed = Entity(target, name or target, area_id=area)
    info = HomeAssistantInfo(
        {target: State(target, "99", attrs or {})}, {target: exposed},
        {area: Area(area, area)} if area else {}, {}, catalog_entities={target: exposed},
    )
    registry = AsyncMock(side_effect=[
        {"exposed_entities": {target: {"conversation": True}}},
        [{"entity_id": target, "state": current, "attributes": attrs or {}}],
        *([{"entity_id": target, "state": state, "attributes": attrs or {}}] for state in readback),
    ])
    hass = SimpleNamespace(_registry_command=registry, call_service=AsyncMock())
    return SimpleNamespace(hass=hass, hass_info=info)


def pending_response(*items):
    return {SHOPPING_ENTITY: {"items": [
        {"uid": uid, "summary": name, "status": status} for uid, name, status in items
    ]}}


class RecognitionTests(unittest.TestCase):
    def test_exact_pinned_sensor_in_each_room(self):
        for phrase, target in (
            ("nello Studio", "termometro_studio"),
            ("in Studio Hobby", "termometro_hobby"),
            ("del bagno", "termometro_bagno"),
            ("in sala", "termometro_salone"),
            ("nella camera da letto", "termostato_camera_da_letto"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(
                    recognize_home_extra(f"Quanti gradi ci sono {phrase}?", "it-IT"),
                    HomeExtra("sensor", f"sensor.{target}_temperature"),
                )
                self.assertEqual(
                    recognize_home_extra(f"Qual è l’umidità {phrase}?", "it"),
                    HomeExtra("sensor", f"sensor.{target}_humidity"),
                )
        self.assertEqual(
            recognize_home_extra("Vorrei sapere l'umidità in sala", "it").target,
            "sensor.termometro_salone_humidity",
        )
        self.assertEqual(
            recognize_home_extra("Quanti gradi ci sono in corridoio?", "it").kind,
            "unsupported",
        )
        self.assertIsNone(recognize_home_extra("Imposta la temperatura in bagno a 22 gradi", "it"))

    def test_only_explicit_led_command(self):
        for text, value in (
            ("Accendi led cucina", "on"),
            ("Per favore, spegni il LED della cucina", "off"),
            ("Puoi spegnere il LED in cucina?", "off"),
        ):
            self.assertEqual(recognize_home_extra(text, "it"), HomeExtra("led", LED_ENTITY, value))
        for text in (
            "Accendi la luce cucina", "Spegni il LED della veranda", "Accendi la cucina",
            "Non accendere il LED cucina", "Accendi il LED cucina se è sera",
            "Accendi il LED cucina e poi spegni il bagno",
        ):
            self.assertIsNone(recognize_home_extra(text, "it"))

    def test_shopping_accepts_named_items_and_reserves_unsupported_turns(self):
        for text, kind, value in (
            ("Cosa c’è nella lista della spesa?", "shopping_list", ""),
            ("Mi aggiungi il pane alla lista della spesa?", "shopping_add", "pane"),
            ("Metti nella lista della spesa l'Olio d’oliva", "shopping_add", "Olio d'oliva"),
            ("Spunta il latte dalla lista della spesa", "shopping_complete", "latte"),
            ("Segna il pane come comprato nella lista della spesa.", "shopping_complete", "pane"),
        ):
            with self.subTest(text=text):
                self.assertEqual(recognize_home_extra(text, "it"), HomeExtra(kind, SHOPPING_ENTITY, value))

        for text in (
            "Svuota la lista della spesa",
            "Cancella il latte dalla lista della spesa",
            "Non aggiungere il latte alla lista della spesa",
            "Aggiungi alla lista della spesa",
            "Aggiungi il latte e il pane alla lista della spesa",
            "Aggiungi il latte e spegni la luce alla lista della spesa",
            "Aggiungi alla lista della spesa latte, spegni la luce",
            "Aggiungi il latte alla lista della spesa e spegni la luce",
            "Accendi il LED cucina e aggiungi latte alla lista della spesa",
            "Aggiungi latte alla lista della spesa alla lista della spesa",
            "Aggiungi il latte alla li\u200bsta della spesa",
        ):
            with self.subTest(text=text):
                self.assertEqual(recognize_home_extra(text, "it"), HomeExtra("unsupported", SHOPPING_ENTITY))
        for text in ("Add milk to lista della spesa", "Add milk to the shopping list"):
            self.assertEqual(
                recognize_home_extra(text, "en"),
                HomeExtra("unsupported", SHOPPING_ENTITY),
            )


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_temperature_and_humidity_use_the_current_state(self):
        for target, label, unit, value, text in (
            (BATH_TEMPERATURE, "temperature", "°C", "-3.50", "La temperatura in bagno è -3,5 gradi."),
            (BATH_HUMIDITY, "humidity", "%", "55.20", "L’umidità in bagno è 55,2 per cento."),
        ):
            attrs = {"device_class": label, "unit_of_measurement": unit}
            state = home_with(target, value, area="bagno", attrs=attrs)
            result = await execute_home_extra(state, HomeExtra("sensor", target))
            self.assertEqual(result.text, text)
            self.assertEqual(result.issue, "")
            self.assertEqual(state.hass._registry_command.await_args_list, [
                call({"type": "homeassistant/expose_entity/list"}), call({"type": "get_states"}),
            ])
            state.hass.call_service.assert_not_called()

    async def test_sensor_refuses_invalid_or_unavailable_values(self):
        for value, device_class, unit in (
            ("unknown", "humidity", "%"), ("unavailable", "humidity", "%"),
            ("55", "temperature", "%"), ("55", "humidity", "°C"),
            ("101", "humidity", "%"), ("-1", "humidity", "%"), ("nan", "humidity", "%"),
        ):
            with self.subTest(value=value, device_class=device_class, unit=unit):
                state = home_with(BATH_HUMIDITY, value, area="bagno", attrs={
                    "device_class": device_class, "unit_of_measurement": unit,
                })
                result = await execute_home_extra(state, HomeExtra("sensor", BATH_HUMIDITY))
                self.assertEqual(result.issue, "target-unavailable")
                self.assertIn("non è disponibile", result.text)

    async def test_invalid_cached_topology_and_revoked_assist_exposure_block_led(self):
        for area, name, revoked in (
            ("studio", "LED cucina", False), ("cucina", "Luce veranda", False),
            ("cucina", "LED cucina", True),
        ):
            state = home_with(LED_ENTITY, "on", area=area, name=name)
            request = HomeExtra("led", LED_ENTITY, "off")
            if revoked:
                state.hass._registry_command.side_effect = [
                    {"exposed_entities": {LED_ENTITY: {"conversation": False}}},
                ]
            self.assertEqual(home_extra_exposed(state, request), revoked)
            result = await execute_home_extra(state, request)
            self.assertEqual(result.issue, "target-unavailable")
            state.hass.call_service.assert_not_called()

    async def test_led_uses_only_the_pinned_switch_and_acknowledgement(self):
        state = home_with(LED_ENTITY, "off", area="cucina", name="LED cucina", readback=("off", "on"))
        can_send = lambda: True
        result = await execute_home_extra(state, HomeExtra("led", LED_ENTITY, "on"), can_send=can_send)
        self.assertEqual(result.text, "LED cucina acceso.")
        self.assertFalse(result.accepted)
        state.hass.call_service.assert_awaited_once_with(
            "switch", "turn_on", target={"entity_id": LED_ENTITY}, timeout=4, can_send=can_send,
        )

        state = home_with(LED_ENTITY, "on", area="cucina", name="LED cucina")
        state.hass.call_service.side_effect = ServiceDispatchError("service-rejected")
        result = await execute_home_extra(state, HomeExtra("led", LED_ENTITY, "off"))
        self.assertEqual(result.issue, "service-rejected")
        self.assertNotIn("spento", result.text)

    async def test_led_distinguishes_accepted_command_from_verified_state(self):
        state = home_with(LED_ENTITY, "off", area="cucina", name="LED cucina", readback=("off", "off"))
        result = await execute_home_extra(state, HomeExtra("led", LED_ENTITY, "on"))
        self.assertTrue(result.accepted)
        self.assertIn("accettato", result.text)
        self.assertEqual(result.issue, "")
        state.hass.call_service.assert_awaited_once()

    async def test_dry_runs_do_not_request_home_assistant(self):
        for request, area, name in (
            (HomeExtra("sensor", BATH_HUMIDITY), "bagno", None),
            (HomeExtra("led", LED_ENTITY, "off"), "cucina", "LED cucina"),
            (HomeExtra("shopping_list", SHOPPING_ENTITY), None, None),
            (HomeExtra("shopping_add", SHOPPING_ENTITY, "pane"), None, None),
            (HomeExtra("shopping_complete", SHOPPING_ENTITY, "pane"), None, None),
        ):
            state = home_with(request.target, area=area, name=name)
            result = await execute_home_extra(state, request, dry_run=True)
            self.assertIn("Simulazione", result.text)
            self.assertEqual(result.issue, "")
            state.hass._registry_command.assert_not_called()
            state.hass.call_service.assert_not_called()

    async def test_shopping_reads_only_pending_summaries(self):
        state = home_with(SHOPPING_ENTITY, "1")
        state.hass.call_service.return_value = pending_response(
            ("opaque-1", "latte", "needs_action"), ("opaque-2", "voce completata", "completed"),
        )
        result = await execute_home_extra(state, HomeExtra("shopping_list", SHOPPING_ENTITY))
        self.assertIn("latte", result.text)
        self.assertNotIn("opaque", result.text)
        self.assertNotIn("voce completata", result.text)
        state.hass.call_service.assert_awaited_once_with(
            "todo", "get_items", service_data={"status": ["needs_action"]},
            target={"entity_id": SHOPPING_ENTITY}, return_response=True, timeout=4,
        )

    async def test_add_and_complete_only_exact_named_items(self):
        state = home_with(SHOPPING_ENTITY, "0")
        result = await execute_home_extra(state, HomeExtra("shopping_add", SHOPPING_ENTITY, "Latte"))
        self.assertIn("Ho aggiunto Latte", result.text)
        state.hass.call_service.assert_awaited_once_with(
            "todo", "add_item", service_data={"item": "Latte"},
            target={"entity_id": SHOPPING_ENTITY}, timeout=4, can_send=None,
        )

        state = home_with(SHOPPING_ENTITY, "2")
        state.hass.call_service.side_effect = [pending_response(
            ("opaque-1", "LATTE", "needs_action"),
            ("opaque-2", "latte intero", "needs_action"),
            ("opaque-3", "latte", "completed"),
        ), None]
        result = await execute_home_extra(state, HomeExtra("shopping_complete", SHOPPING_ENTITY, "latte"))
        self.assertEqual(result.text, "Ho spuntato latte dalla lista della spesa.")
        self.assertEqual(state.hass.call_service.await_args_list[-1], call(
            "todo", "update_item", service_data={"item": "opaque-1", "status": "completed"},
            target={"entity_id": SHOPPING_ENTITY}, timeout=4, can_send=None,
        ))

    async def test_completion_aborts_on_missing_ambiguous_or_malformed_matches(self):
        for response, issue in (
            (pending_response(("opaque-1", "latte intero", "needs_action")), "shopping-item-not-found"),
            (pending_response(("opaque-1", "latte", "needs_action"),
                              ("opaque-2", "LATTE", "needs_action")), "shopping-item-ambiguous"),
            ({}, "service-error"),
        ):
            with self.subTest(issue=issue):
                state = home_with(SHOPPING_ENTITY, "2")
                state.hass.call_service.return_value = response
                result = await execute_home_extra(state, HomeExtra("shopping_complete", SHOPPING_ENTITY, "latte"))
                self.assertEqual(result.issue, issue)
                self.assertEqual(state.hass.call_service.await_count, 1)

    async def test_unavailable_list_and_service_failures_report_no_success(self):
        state = home_with(SHOPPING_ENTITY, "unavailable")
        result = await execute_home_extra(state, HomeExtra("shopping_add", SHOPPING_ENTITY, "latte"))
        self.assertEqual(result.issue, "target-unavailable")
        state.hass.call_service.assert_not_called()

        state = home_with(SHOPPING_ENTITY, "1")
        state.hass.call_service.side_effect = TimeoutError
        result = await execute_home_extra(state, HomeExtra("shopping_add", SHOPPING_ENTITY, "latte"))
        self.assertEqual(result.issue, "service-error")
        self.assertNotIn("aggiunto", result.text)


if __name__ == "__main__":
    unittest.main()

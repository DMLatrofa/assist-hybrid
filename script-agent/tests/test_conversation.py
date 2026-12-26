import asyncio
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator, SessionStore
from hass_api import Tool


def fixture():
    tool = Tool(name="light", tool={"type": "function", "function": {
        "name": "light", "parameters": {"type": "object", "properties": {
            "target": {"type": "string"}, "brightness": {"type": "integer"}},
            "required": ["target"]}}}, name_map={"target": {"Studio": ["light.studio"]}},
        intent_actions={"on": {}, "set": {}})
    def recognize(text, language):
        if text == "accendi studio":
            return [("light", {"target": "Studio"})], ""
        if text == "accendi":
            return [("light", {})], ""
        if "30%" in text and "Studio" in text:
            return [("light", {"target": "Studio", "brightness": 30})], ""
        if "accendi" in text and "studio" in text.lower():
            return [("light", {"target": "Studio"})], ""
        return [], "risposta"
    return SimpleNamespace(tools={"light": tool}, geometry=None,
        recognizer=SimpleNamespace(get_tool_calls=recognize),
        hass=SimpleNamespace(call_service=AsyncMock()),
        llama_executor=ThreadPoolExecutor(max_workers=1))


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Restricted sandboxes can suppress asyncio's thread wakeup socket.
        self._running = True
        async def heartbeat():
            while self._running:
                await asyncio.sleep(0.001)
        self._heartbeat = asyncio.create_task(heartbeat())
        self.state = fixture()
        self.coordinator = ConversationCoordinator(self.state)

    async def asyncTearDown(self):
        self._running = False
        await self._heartbeat
        self.state.llama_executor.shutdown()

    async def test_incomplete_lists_never_fall_back_to_a_single_action(self):
        for suffix in ("e", "poi", "e...", "e poi!", "ed", "quindi"):
            result = await self.coordinator.handle(suffix, "accendi studio " + suffix, "it")
            self.assertFalse(result.calls, suffix)
        self.state.hass.call_service.assert_not_awaited()

    async def test_memory_isolated_and_reference(self):
        first = await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(first.kind, "accepted")
        second = await self.coordinator.handle("a", "ora mettila al 30%", "it")
        self.assertEqual(second.kind, "accepted")
        other = await self.coordinator.handle("b", "ora mettila al 30%", "it")
        self.assertNotEqual(other.kind, "accepted")
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_pending_clarification_cancel_and_change(self):
        result = await self.coordinator.handle("a", "accendi", "it")
        self.assertEqual(result.kind, "clarify")
        result = await self.coordinator.handle("a", "studio", "it")
        self.assertEqual(result.kind, "accepted")
        await self.coordinator.handle("a", "accendi", "it")
        result = await self.coordinator.handle("a", "annulla", "it")
        self.assertEqual(result.kind, "cancelled")
        self.assertEqual(self.state.hass.call_service.await_count, 1)
        await self.coordinator.handle("a", "accendi", "it")
        result = await self.coordinator.handle("a", "come va il tempo", "it")
        self.assertNotEqual(result.kind, "accepted")
        self.assertEqual(self.state.hass.call_service.await_count, 1)

    async def test_duplicate_turn_id_and_parallel_requests(self):
        results = await asyncio.gather(*[self.coordinator.handle("a", "accendi studio", "it", turn_id="one") for _ in range(5)])
        self.assertTrue(all(r.kind == "accepted" for r in results))
        self.assertEqual(self.state.hass.call_service.await_count, 1)
        await self.coordinator.handle("a", "accendi studio", "it", turn_id="two")
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_planning_has_no_effect_and_execution_failure_is_reported(self):
        plan = await self.coordinator.plan("a", "accendi studio", "it")
        self.assertEqual(plan.kind, "action")
        self.state.hass.call_service.assert_not_called()
        self.state.hass.call_service.side_effect = TimeoutError()
        result = await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(result.kind, "error")

    async def test_cancel_and_topic_change_discard_pending_context(self):
        for cancel in ("no", "non farlo", "lascia perdere"):
            await self.coordinator.handle("a", "accendi", "it")
            result = await self.coordinator.handle("a", cancel, "it")
            self.assertEqual(result.kind, "cancelled")
            await self.coordinator.handle("a", "studio", "it")
        await self.coordinator.handle("a", "accendi", "it")
        await self.coordinator.handle("a", "come va il tempo", "it")
        await self.coordinator.handle("a", "studio", "it")
        self.state.hass.call_service.assert_not_called()

    async def test_cancel_or_change_breaks_pronoun_resolution_and_preserves_history(self):
        for index, change in enumerate(("no", "non farlo", "come va il tempo")):
            session = str(index)
            first = await self.coordinator.handle(session, "accendi studio", "it")
            self.assertEqual(first.kind, "accepted")
            pending = await self.coordinator.handle(session, "spegni", "it")
            self.assertEqual(pending.kind, "clarify")
            await self.coordinator.handle(session, change, "it")
            before = self.state.hass.call_service.await_count
            await self.coordinator.handle(session, "studio", "it")
            self.assertEqual(self.state.hass.call_service.await_count, before)
            result = await self.coordinator.handle(session, "ora mettila al 30%", "it")
            self.assertIn("missing-reference", result.issues)
            self.assertEqual(self.state.hass.call_service.await_count, before)
            history = self.coordinator.store.get(session).history
            self.assertTrue(any(turn.user == "accendi studio" for turn in history))
            self.assertTrue(any(turn.user == "spegni" for turn in history))

    async def test_abandoned_no_id_result_expires_for_later_deliberate_repeat(self):
        now = [0.0]
        self.coordinator = ConversationCoordinator(self.state, SessionStore(clock=lambda: now[0]))
        started, release = asyncio.Event(), asyncio.Event()
        async def service(*args, **kwargs):
            started.set()
            await release.wait()
        self.state.hass.call_service.side_effect = service
        task = asyncio.create_task(self.coordinator.handle("a", "accendi studio", "it"))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.02)
        await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(self.state.hass.call_service.await_count, 1)
        now[0] = 10
        await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_unknown_no_id_outcome_is_not_immediately_retried(self):
        now = [0.0]
        self.coordinator = ConversationCoordinator(self.state, SessionStore(clock=lambda: now[0]))
        self.state.hass.call_service.side_effect = TimeoutError()
        first = await self.coordinator.handle("a", "accendi studio", "it")
        second = await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual((first.kind, second.kind), ("error", "error"))
        self.state.hass.call_service.assert_awaited_once()
        now[0] = 61
        await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_short_topic_change_never_reuses_pending_command(self):
        seen = []
        recognize = self.state.recognizer.get_tool_calls
        def capture(text, language):
            seen.append(text)
            return recognize(text, language)
        self.state.recognizer.get_tool_calls = capture
        await self.coordinator.handle("a", "accendi", "it")
        await self.coordinator.handle("a", "parliamo di musica", "it")
        await self.coordinator.handle("a", "studio", "it")
        self.assertNotIn("accendi parliamo di musica", seen)
        self.state.hass.call_service.assert_not_called()

    async def test_disconnect_after_first_call_does_not_dispatch_remaining_calls(self):
        from test_light_levels import fixture as level_fixture
        started, release = asyncio.Event(), asyncio.Event()
        async def service(*args, **kwargs):
            started.set()
            await release.wait()
        self.state.hass.call_service.side_effect = service
        state = level_fixture()
        state.hass = self.state.hass
        state.hass.check_services = AsyncMock()
        coordinator = ConversationCoordinator(state)
        command = "accendi studio e cucina"
        task = asyncio.create_task(coordinator.handle("a", command, "it", turn_id="one"))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.02)
        result = await coordinator.handle("a", command, "it", turn_id="one")
        self.assertEqual(result.kind, "error")
        self.assertEqual(result.results[0]["status"], "accepted")
        self.state.hass.call_service.assert_awaited_once()

    async def test_unknown_service_result_is_cached_for_turn(self):
        self.state.hass.call_service.side_effect = TimeoutError()
        first = await self.coordinator.handle("a", "accendi studio", "it", turn_id="one")
        second = await self.coordinator.handle("a", "accendi studio", "it", turn_id="one")
        self.assertEqual(first.results[0]["status"], "unknown")
        self.assertEqual(second.kind, "error")
        self.state.hass.call_service.assert_awaited_once()

    async def test_last_waiter_cancelled_during_planning_never_dispatches(self):
        import threading
        started, release = threading.Event(), threading.Event()
        recognize = self.state.recognizer.get_tool_calls
        def slow(text, language):
            started.set()
            release.wait(2)
            return recognize(text, language)
        self.state.recognizer.get_tool_calls = slow
        task = asyncio.create_task(self.coordinator.handle("a", "accendi studio", "it"))
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.02)
        self.state.hass.call_service.assert_not_called()

    async def test_one_cancelled_waiter_does_not_cancel_other(self):
        import threading
        started, release = threading.Event(), threading.Event()
        recognize = self.state.recognizer.get_tool_calls
        def slow(text, language):
            started.set()
            release.wait(2)
            return recognize(text, language)
        self.state.recognizer.get_tool_calls = slow
        first = asyncio.create_task(self.coordinator.handle("a", "accendi studio", "it"))
        second = asyncio.create_task(self.coordinator.handle("a", "accendi studio", "it"))
        while not started.is_set():
            await asyncio.sleep(0.001)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        release.set()
        self.assertEqual((await second).kind, "accepted")
        self.state.hass.call_service.assert_awaited_once()

    async def test_changed_configuration_after_planning_prevents_dispatch(self):
        from unittest.mock import patch
        original = self.coordinator._plan
        async def change(*args):
            result = await original(*args)
            self.state.tools = dict(self.state.tools)
            return result
        with patch.object(self.coordinator, "_plan", side_effect=change):
            result = await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(result.kind, "error")
        self.state.hass.call_service.assert_not_called()

    async def test_revision_change_even_if_rebuild_finished_prevents_dispatch(self):
        from unittest.mock import patch
        original = self.coordinator._plan
        async def change(*args):
            result = await original(*args)
            self.state.configuration_revision += 1
            return result
        with patch.object(self.coordinator, "_plan", side_effect=change):
            result = await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(result.kind, "error")
        self.state.hass.call_service.assert_not_called()

    async def test_disconnected_dispatched_turn_is_not_retried(self):
        started, release = asyncio.Event(), asyncio.Event()
        async def service(*args, **kwargs):
            started.set()
            await release.wait()
        self.state.hass.call_service.side_effect = service
        task = asyncio.create_task(self.coordinator.handle("a", "accendi studio", "it"))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.02)
        result = await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(result.kind, "accepted")
        self.state.hass.call_service.assert_awaited_once()

    async def test_overlapping_requests_without_turn_id_coalesce(self):
        results = await asyncio.gather(*[
            self.coordinator.handle("a", "accendi studio", "it") for _ in range(4)
        ])
        self.assertTrue(all(result.kind == "accepted" for result in results))
        self.assertEqual(self.state.hass.call_service.await_count, 1)
        await self.coordinator.handle("a", "accendi studio", "it")
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_dry_run_keeps_context_without_effects(self):
        first = await self.coordinator.handle("test", "accendi studio", "it", dry_run=True)
        second = await self.coordinator.handle("test", "ora mettila al 30%", "it", dry_run=True)
        self.assertEqual((first.kind, second.kind), ("action", "action"))
        self.state.hass.call_service.assert_not_called()

    async def test_wyoming_continuation_and_isolation(self):
        from intent_server import ScriptAgentEventHandler
        from wyoming.asr import Transcript
        from wyoming.handle import Handled
        import threading
        self.state.model_rebuilding = threading.Event()
        self.state.recognizer.ready = True
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = self.state
        handler.write_event = AsyncMock()
        async def send(text, session):
            await handler._handle_event(Transcript(text=text, language="it",
                context={"conversation_id": session}).event())
            return Handled.from_event(handler.write_event.await_args.args[0])
        first = await send("accendi", "a")
        self.assertTrue(first.continue_conversation)
        self.assertEqual(first.context["conversation_id"], "a")
        await send("studio", "b")
        self.state.hass.call_service.assert_not_called()
        accepted = await send("studio", "a")
        self.state.hass.call_service.assert_awaited_once()
        self.assertFalse(accepted.continue_conversation)
        self.assertEqual(accepted.context["conversation_id"], "a")
        following = await send("ora mettila al 30%", "a")
        self.assertEqual(self.state.hass.call_service.await_count, 2)
        self.assertFalse(following.continue_conversation)

    def test_expiry_and_budget(self):
        now = [0.0]
        store = SessionStore(ttl=5, max_turns=2, clock=lambda: now[0])
        session = store.get("a")
        session.record("one", "1")
        session.record("two", "2")
        session.record("three", "3")
        self.assertEqual([t.user for t in session.history], ["two", "three"])
        now[0] = 6
        self.assertEqual(list(store.get("a").history), [])

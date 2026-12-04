"""两个新范式的完整模拟采集，核对网页进度、事件、马达命令和实际数据切片。"""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import ApplicationService, SessionForm
from config import DATA_FILENAME, MODE_SWITCH_PURE_MI, MODE_TACTILE_MI_V2
from load_session import extract_trial, load_session
from test_pipeline import wait_until


class MultistageTest(unittest.IsolatedAsyncioTestCase):
    async def configure(self, mode):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / DATA_FILENAME
        service = ApplicationService(demo=True, time_scale=0.2)
        self.addAsyncCleanup(service.stop)
        await service.start()
        await service.configure_session(SessionForm(
            experiment_mode=mode, subject_id="STAGES", experiment_date="2026-12-04",
            left_trials=0, right_trials=1, output_dir=folder.name, haptic_intensity=0.7,
        ))
        await wait_until(lambda: service.state_payload()["can_start"])
        self.states = []
        record = service._record_event

        def observe(**kwargs):
            if kwargs["trial_id"] == 1:
                state = service.state_payload()
                self.states.append((state["stage"], state["progress"]))
            return record(**kwargs)

        service._record_event = observe
        return service

    async def test_switch_one_direction_three_windows_one_progress_bar(self):
        service = await self.configure(MODE_SWITCH_PURE_MI)
        self.assertIsNone(service.haptics)
        self.assertIsNone(service.feedback)
        await service.start_experiment()
        await wait_until(lambda: service.stage == "complete")
        session = load_session(self.path)
        self.assertEqual(len(session["trials"]), 1)
        self.assertEqual(len(session["haptic_commands"]), 0)
        events = session["events"]
        events = events[events["trial_id"] == 1]
        self.assertEqual(events["event_code"].tolist(), [110, 220, 300, 310, 220, 300, 310, 220, 300, 400])
        self.assertEqual([s for s, _ in self.states[:-1]], [
            "rest", "cue", "imagery", "switch_rest", "cue", "imagery", "switch_rest", "cue", "imagery",
        ])
        progress = [p for _, p in self.states[1:]]
        np.testing.assert_allclose(progress, np.arange(9) / 8, atol=0.06)
        for segment, i in enumerate((1, 4, 7), start=1):
            start, stop = events["sample_index"][[i, i + 2]]
            self.assertGreater(stop, start)
            np.testing.assert_array_equal(
                extract_trial(session, 1, window="motor_imagery", segment=segment),
                session["raw_uv"][start:stop],
            )

    async def test_v2_alternates_on_cued_side_and_stops_before_arrow(self):
        service = await self.configure(MODE_TACTILE_MI_V2)
        await service.start_experiment()
        await wait_until(lambda: service.stage == "complete")
        session = load_session(self.path)
        events = session["events"]
        events = events[events["trial_id"] == 1]
        self.assertEqual(events["event_code"].tolist(), [110, 120, 130, 220, 300, 400])
        self.assertEqual([s for s, _ in self.states[:-1]], ["rest", "sensation", "sensation", "cue", "imagery"])
        np.testing.assert_allclose([p for _, p in self.states], [0, 0, .75, 0, 1.5 / 5.5, 1], atol=.08)
        commands = session["haptic_commands"]
        positive = commands[commands["percentage"] > 0]
        self.assertEqual(set(positive["motor_id"]), {1})
        self.assertEqual(set(positive["percentage"]), {70, 55})
        self.assertTrue(np.all(positive["requested_wall_time_s"] >= events[1]["wall_time_s"]))
        for side in (0, 1):
            last = commands[commands["motor_id"] == side][-1]
            self.assertEqual(last["percentage"], 0)
            self.assertTrue(last["success"])
            self.assertLess(last["acknowledged_wall_time_s"], events[3]["wall_time_s"])
        for window in ("stimulation", "post_stimulation_rest", "motor_imagery"):
            self.assertGreater(len(extract_trial(session, 1, window=window)), 0)

    async def test_v2_never_cues_while_stop_is_pending(self):
        service = await self.configure(MODE_TACTILE_MI_V2)
        zero = service.haptics._zero_all

        async def delayed_stop(**kwargs):
            if kwargs.get("context") == "trial":
                await asyncio.sleep(0.4)
            await zero(**kwargs)

        with patch.object(service.haptics, "_zero_all", delayed_stop):
            await service.start_experiment()
            await wait_until(lambda: service.last_outcome == "incomplete")
        self.assertNotIn("cue", [s for s, _ in self.states])
        self.assertIn("停振", service.last_message)
        self.assertEqual(len(load_session(self.path)["raw_uv"]), 0)

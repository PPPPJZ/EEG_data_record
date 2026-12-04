from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from config import (
    CHANNEL_COUNT,
    EEGStreamConfig,
    CLASS_LEFT,
    EVENT_CUE_END,
    EVENT_CUE_LEFT,
    EVENT_RECORDING_START,
    EVENT_TRIAL_END,
    EVENT_TRIAL_START,
    MODE_SWITCH_PURE_MI,
    MODE_TACTILE_MI_V2,
)
from experiment import build_trial_plans, create_session_config
from load_session import extract_trial, load_session
from storage import SessionWriter, ensure_empty_output_dir, write_session_readme


class SessionWriterTest(unittest.TestCase):
    def _record_trial(self, mode, phases):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        config = create_session_config(
            subject_id="WINDOWS", experiment_date="2026-12-04", description="",
            left_trials=1, right_trials=0, output_dir=temporary.name, experiment_mode=mode,
        )
        plans = build_trial_plans([CLASS_LEFT], experiment_mode=mode)
        writer = SessionWriter(config, plans)
        writer.begin_recording()
        for index, (code, planned, sample, boundary) in enumerate(phases):
            # 每个值等于文件中的采样索引，刻意让分块边界偏离标称时间。
            values = np.arange(writer.sample_count, sample)
            if values.size:
                writer.append_samples(np.tile(values, (CHANNEL_COUNT, 1)))
            actual = planned + index * 0.001
            position = writer.append_event(
                event_code=code, trial_id=1, class_id=CLASS_LEFT,
                planned_time_s=planned, actual_time_s=actual,
            )
            if boundary:
                writer.mark_trial_boundary(
                    trial_id=1, boundary=boundary, actual_time_s=actual, sample_index=position,
                )
        writer.finalize(status="complete", actual_duration_s=actual, malformed_packets_at_end=0)
        readme = write_session_readme(config, plans, status="complete").read_text(encoding="utf-8")
        return load_session(writer.path), readme

    def test_v2_preserves_stimulation_and_quiet_interval_outside_imagery(self):
        session, readme = self._record_trial(MODE_TACTILE_MI_V2, [
            (110, 0, 0, "rest_start"), (120, 2.5, 617, None), (130, 5.5, 1371, None),
            (210, 6.5, 1621, "cue_start"), (300, 8, 1997, "cue_end"), (400, 12, 2998, "trial_end"),
        ])
        for window, start, end in (
            ("whole_trial", 0, 2998), ("stimulation", 617, 1371),
            ("post_stimulation_rest", 1371, 1621), ("motor_imagery", 1621, 2998),
            ("arrow_visible", 1621, 1997), ("imagery_black", 1997, 2998),
        ):
            np.testing.assert_array_equal(extract_trial(session, 1, window=window)[:, 0], np.arange(start, end))
        self.assertIn("静息感受震动", readme)
        self.assertIn("6.5–8 s", readme)
        self.assertIn("运动想象期间不震动", readme)

    def test_switch_uses_three_actual_windows_and_rejects_corrupted_events(self):
        session, readme = self._record_trial(MODE_SWITCH_PURE_MI, [
            (110, 0, 0, "rest_start"), (210, 3, 745, "cue_start"), (300, 4, 995, "cue_end"),
            (310, 5, 1241, None), (210, 6, 1497, None), (300, 7, 1743, None),
            (310, 8, 1996, None), (210, 9, 2249, None), (300, 10, 2501, None),
            (400, 11, 2749, "trial_end"),
        ])
        self.assertEqual(len(session["trials"]), 1)
        self.assertEqual(extract_trial(session, 1).shape, (2749, CHANNEL_COUNT))
        self.assertIn("5–6 s", readme)
        self.assertIn("8–9 s", readme)
        self.assertIn("segment=i", readme)
        for i, (cue, black, stop) in enumerate(((745, 995, 1241), (1497, 1743, 1996), (2249, 2501, 2749)), 1):
            for window, start, end in (
                ("motor_imagery", cue, stop), ("arrow_visible", cue, black), ("imagery_black", black, stop),
            ):
                actual = extract_trial(session, 1, window=window, segment=i)
                np.testing.assert_array_equal(actual[:, 0], np.arange(start, end))
        for segment in (None, 0, 4, True):
            with self.assertRaisesRegex(ValueError, "segment"):
                extract_trial(session, 1, window="motor_imagery", segment=segment)
        original = session["events"]
        for key, index, value in (
            ("event_code", 4, 220), ("class_id", 5, 1), ("sample_index", 5, 1),
            ("sample_index", 1, 746), ("planned_time_s", 5, 6.8), ("actual_time_s", 6, np.nan),
        ):
            session["events"] = original.copy()
            session["events"][key][index] = value
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                extract_trial(session, 1, window="motor_imagery", segment=2)

    def test_writes_self_contained_hdf5_and_trial_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "session"
            config = create_session_config(
                subject_id="S001",
                experiment_date="2026-09-21",
                description="storage test",
                left_trials=1,
                right_trials=0,
                output_dir=str(output_dir),
                random_seed=9,
            )
            plans = build_trial_plans([CLASS_LEFT])
            stream = EEGStreamConfig()
            writer = SessionWriter(config, plans, stream=stream)
            writer.begin_recording()
            writer.append_event(
                event_code=EVENT_RECORDING_START,
                trial_id=-1,
                class_id=-1,
                planned_time_s=0.0,
                actual_time_s=0.0,
            )
            rest_index = writer.append_event(
                event_code=EVENT_TRIAL_START,
                trial_id=1,
                class_id=CLASS_LEFT,
                planned_time_s=0.0,
                actual_time_s=0.0,
            )
            writer.mark_trial_boundary(
                trial_id=1,
                boundary="rest_start",
                actual_time_s=0.0,
                sample_index=rest_index,
            )

            raw = np.arange(500 * CHANNEL_COUNT, dtype=np.float64).reshape(
                CHANNEL_COUNT, 500
            )
            writer.append_samples(raw[:, :250])
            cue_index = writer.append_event(
                event_code=EVENT_CUE_LEFT,
                trial_id=1,
                class_id=CLASS_LEFT,
                planned_time_s=1.0,
                actual_time_s=1.0,
            )
            writer.mark_trial_boundary(
                trial_id=1,
                boundary="cue_start",
                actual_time_s=1.0,
                sample_index=cue_index,
            )
            writer.append_samples(raw[:, 250:])
            cue_end_index = writer.append_event(
                event_code=EVENT_CUE_END,
                trial_id=1,
                class_id=CLASS_LEFT,
                planned_time_s=2.0,
                actual_time_s=2.0,
            )
            writer.mark_trial_boundary(
                trial_id=1,
                boundary="cue_end",
                actual_time_s=2.0,
                sample_index=cue_end_index,
            )
            trial_end_index = writer.append_event(
                event_code=EVENT_TRIAL_END,
                trial_id=1,
                class_id=CLASS_LEFT,
                planned_time_s=2.0,
                actual_time_s=2.0,
            )
            writer.mark_trial_boundary(
                trial_id=1,
                boundary="trial_end",
                actual_time_s=2.0,
                sample_index=trial_end_index,
            )
            quality = writer.finalize(
                status="complete",
                actual_duration_s=2.0,
                malformed_packets_at_end=0,
            )
            write_session_readme(
                config,
                plans,
                status="complete",
                quality=quality,
                stream=stream,
            )

            session = load_session(output_dir / "motor_imagery.h5")
            whole_trial = extract_trial(session, 1)
            motor_imagery = extract_trial(
                session,
                1,
                signal="raw_uv",
                window="motor_imagery",
            )

            self.assertEqual(session["status"], "complete")
            labels = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "Fp1", "Fp2"]
            self.assertEqual(session["protocol"]["channel_labels"], labels)
            acquisition = session["protocol"]["acquisition"]
            self.assertEqual(acquisition["teacher_channel_labels"], labels)
            self.assertEqual(acquisition["selected_source_channels"], [1, 13, 21, 14, 12, 22, 15, 11, 23, 2, 9])
            self.assertEqual(session["raw_uv"].shape, (500, CHANNEL_COUNT))
            np.testing.assert_allclose(session["raw_uv"], raw.T)
            self.assertIsNone(session["filtered_uv"])
            with self.assertRaisesRegex(ValueError, "未保存"):
                extract_trial(session, 1, signal="filtered_uv")
            self.assertEqual(len(session["trials"]), 1)
            self.assertTrue(bool(session["trials"][0]["completed"]))
            self.assertEqual(whole_trial.shape, (500, CHANNEL_COUNT))
            self.assertEqual(motor_imagery.shape, (250, CHANNEL_COUNT))
            self.assertIn(", ".join(labels), (output_dir / "README.md").read_text(encoding="utf-8"))
            with h5py.File(output_dir / "motor_imagery.h5", "r") as handle:
                self.assertIn("protocol/json", handle)
                self.assertIn("events/table", handle)
                self.assertIn("quality", handle)
                self.assertEqual(list(handle["eeg"].attrs["channel_labels"]), labels)
                self.assertNotIn("eeg/filtered_uv", handle)
                self.assertEqual(handle.attrs["schema_version"], "1.4")

    def test_rejects_nonempty_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "existing.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不是空文件夹"):
                ensure_empty_output_dir(output_dir)


if __name__ == "__main__":
    unittest.main()

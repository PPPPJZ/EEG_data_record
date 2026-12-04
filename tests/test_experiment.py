from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from config import CLASS_LEFT, CLASS_RIGHT
from experiment import (
    build_trial_plans,
    build_trial_sequence,
    create_session_config,
    planned_trial_events,
    protocol_dict,
)


def make_config(output_dir: Path, *, seed: int = 123):
    return create_session_config(
        subject_id="S001",
        experiment_date="2026-09-21",
        description="test",
        left_trials=3,
        right_trials=5,
        output_dir=str(output_dir),
        random_seed=seed,
    )


class SequenceTest(unittest.TestCase):
    def test_sequence_has_exact_requested_counts_and_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = make_config(Path(directory))

            first = build_trial_sequence(config)
            second = build_trial_sequence(config)

        self.assertEqual(first, second)
        self.assertEqual(
            Counter(first),
            Counter({CLASS_LEFT: 3, CLASS_RIGHT: 5}),
        )

    def test_trial_plan_has_required_boundaries(self) -> None:
        plans = build_trial_plans([CLASS_LEFT, CLASS_RIGHT])

        self.assertEqual(plans[0].trial_id, 1)
        self.assertEqual(plans[0].planned_rest_start_s, 0.0)
        self.assertEqual(plans[0].planned_cue_start_s, 2.5)
        self.assertEqual(plans[0].planned_cue_end_s, 4.0)
        self.assertEqual(plans[0].planned_trial_end_s, 8.0)
        self.assertEqual(plans[1].planned_rest_start_s, 8.0)
        self.assertEqual(plans[1].planned_trial_end_s, 16.0)

    def test_nondivisible_trial_count_assigns_blocks(self) -> None:
        plans = build_trial_plans(
            [CLASS_LEFT, CLASS_RIGHT, CLASS_LEFT, CLASS_RIGHT, CLASS_LEFT],
            break_every_trials=2,
        )

        self.assertEqual([plan.block_id for plan in plans], [1, 1, 2, 2, 3])

    def test_new_modes_keep_one_trial_and_index_the_first_arrow(self):
        cases = (
            ("tactile_MI_v2", 12, 6.5, 8, 5.5,
             [(110, 0), (120, 2.5), (130, 5.5), (220, 6.5), (300, 8), (400, 12)]),
            ("switch_pure_MI", 11, 3, 4, 6,
             [(110, 0), (220, 3), (300, 4), (310, 5), (220, 6),
              (300, 7), (310, 8), (220, 9), (300, 10), (400, 11)]),
        )
        for mode, duration, cue, end, imagery, events in cases:
            with self.subTest(mode=mode):
                timing = protocol_dict(experiment_mode=mode)
                self.assertEqual(timing["motor_imagery_window_seconds"], imagery)
                self.assertEqual(timing["task_span_seconds"], duration - cue)
                plans = build_trial_plans([0, 1], 1, experiment_mode=mode)
                self.assertEqual(len(plans), 2)
                self.assertEqual(plans[1].block_id, 2)
                self.assertEqual(plans[1].planned_cue_start_s, duration + cue)
                self.assertEqual(plans[1].planned_cue_end_s, duration + end)
                self.assertEqual(plans[1].planned_trial_end_s, 2 * duration)
                self.assertEqual(planned_trial_events(1, duration, timing),
                                 [(code, duration + t) for code, t in events])

    def test_scheduled_break_count_excludes_final_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = create_session_config(
                subject_id="S001",
                experiment_date="2026-09-21",
                description="",
                left_trials=3,
                right_trials=2,
                break_every_trials=2,
                output_dir=directory,
            )

        self.assertEqual(config.scheduled_break_count, 2)

    def test_rejects_relative_output_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "绝对路径"):
            create_session_config(
                subject_id="S001",
                experiment_date="2026-09-21",
                description="",
                left_trials=1,
                right_trials=1,
                output_dir="relative/path",
            )


if __name__ == "__main__":
    unittest.main()

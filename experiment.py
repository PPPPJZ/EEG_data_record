"""运动想象实验的配置、随机序列和确定性时间计划。"""

from __future__ import annotations

import math
import random
import secrets
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from config import (
    CLASS_LEFT,
    CLASS_NAMES,
    CLASS_RIGHT,
    BREAK_CHIME_REMAINING_SECONDS,
    BREAK_COUNTDOWN_SECONDS,
    BREAK_INSTRUCTION_SECONDS,
    DEFAULT_BREAK_EVERY_TRIALS,
    CUE_SECONDS,
    IMAGERY_BLACK_SECONDS,
    REST_SECONDS,
    PRE_CUE_STIMULATION_SECONDS,
    PRE_CUE_PAUSE_SECONDS,
    SWITCH_REST_SECONDS,
    SWITCH_REPETITIONS,
    SWITCH_CUE_SECONDS,
    SWITCH_IMAGERY_BLACK_SECONDS,
    SWITCH_INTER_REST_SECONDS,
    DEFAULT_HAPTIC_INTENSITY,
    HAPTIC_DEVICE_NAMES,
    HAPTIC_INTENSITY_DIFFERENCE,
    HAPTIC_LEVEL_UUID,
    HAPTIC_STEP_SECONDS,
    HAPTIC_TEST_SECONDS,
    MODE_PURE_MI,
    MODE_TACTILE_MI,
    MODE_TACTILE_MI_V2,
    MODE_SWITCH_PURE_MI,
    EXPERIMENT_MODES,
    MODE_SELF_LEARNING,
    CLASS_NONE,
    DEFAULT_LEARNING_TRIALS,
    SELF_LEARNING_REST_SECONDS,
    SELF_LEARNING_TASK_SECONDS,
    PREPARATION_SECONDS,
    EVENT_TRIAL_START, EVENT_STIM_START, EVENT_STIM_STOP, EVENT_CUE_LEFT, EVENT_CUE_RIGHT,
    EVENT_CUE_END, EVENT_SWITCH_REST, EVENT_SELF_LEARNING_START, EVENT_TRIAL_END,
)


@dataclass(frozen=True)
class SessionConfig:
    subject_id: str
    experiment_date: str
    description: str
    left_trials: int
    right_trials: int
    break_every_trials: int
    output_dir: Path
    random_seed: int
    experiment_mode: str = MODE_PURE_MI
    haptic_intensity: float = DEFAULT_HAPTIC_INTENSITY
    learning_trials: int = DEFAULT_LEARNING_TRIALS
    teacher_model_path: str = ""
    saved_protocol: dict | None = None

    @property
    def protocol(self) -> dict:
        return self.saved_protocol if self.saved_protocol is not None else protocol_dict(
            self.break_every_trials, experiment_mode=self.experiment_mode,
            haptic_intensity=self.haptic_intensity,
        )

    @property
    def self_learning_enabled(self) -> bool:
        return self.experiment_mode == MODE_SELF_LEARNING

    @property
    def tactile_enabled(self) -> bool:
        return self.experiment_mode in (MODE_TACTILE_MI, MODE_TACTILE_MI_V2)

    @property
    def haptic_low_intensity(self) -> float:
        if self.saved_protocol is not None and self.tactile_enabled:
            return float(self.protocol["haptic_stimulation"]["low_intensity"])
        return round(max(0.0, self.haptic_intensity - HAPTIC_INTENSITY_DIFFERENCE), 2)

    @property
    def total_trials(self) -> int:
        if self.self_learning_enabled:
            return self.learning_trials
        return self.left_trials + self.right_trials

    @property
    def expected_duration_seconds(self) -> float:
        return self.total_trials * self.protocol["trial_seconds"]

    @property
    def scheduled_break_count(self) -> int:
        return max(0, (self.total_trials - 1) // self.break_every_trials)

    @property
    def minimum_session_duration_seconds(self) -> float:
        break_seconds = self.protocol["break_instruction_seconds"] + self.protocol["break_countdown_seconds"]
        return self.expected_duration_seconds + self.scheduled_break_count * break_seconds

    def as_serializable_dict(self) -> dict:
        result = asdict(self)
        result.pop("saved_protocol", None)  # 协议只存于 protocol/json。
        result["output_dir"] = str(self.output_dir)
        result["total_trials"] = self.total_trials
        result["expected_duration_seconds"] = self.expected_duration_seconds
        result["scheduled_break_count"] = self.scheduled_break_count
        result["minimum_session_duration_seconds"] = (
            self.minimum_session_duration_seconds
        )
        return result


@dataclass(frozen=True)
class TrialPlan:
    trial_id: int
    block_id: int
    class_id: int
    planned_rest_start_s: float
    planned_cue_start_s: float
    planned_cue_end_s: float
    planned_trial_end_s: float

    @property
    def class_name(self) -> str:
        return CLASS_NAMES.get(self.class_id, "unknown")


def validate_form_values(
    *,
    subject_id: str,
    experiment_date: str,
    description: str,
    left_trials: int,
    right_trials: int,
    break_every_trials: int,
    output_dir: str,
) -> tuple[str, str, str, int, int, int, Path]:
    clean_subject_id = subject_id.strip()
    if not clean_subject_id:
        raise ValueError("受试者编号不能为空")
    if len(clean_subject_id) > 80:
        raise ValueError("受试者编号不能超过 80 个字符")

    try:
        date.fromisoformat(experiment_date)
    except ValueError as exc:
        raise ValueError("实验日期必须是 YYYY-MM-DD 格式") from exc

    if left_trials < 0 or right_trials < 0:
        raise ValueError("左右手 trial 数不能为负数")
    if left_trials + right_trials <= 0:
        raise ValueError("至少需要设置一个 trial")
    if left_trials + right_trials > 10_000:
        raise ValueError("单次实验的 trial 总数不能超过 10000")
    if break_every_trials <= 0:
        raise ValueError("组间休息间隔 N 必须是正整数")
    if break_every_trials > 10_000:
        raise ValueError("组间休息间隔 N 不能超过 10000")

    output_path = Path(output_dir).expanduser()
    if not output_path.is_absolute():
        raise ValueError("实验数据记录文件夹必须使用绝对路径")

    return (
        clean_subject_id,
        experiment_date,
        description.strip(),
        int(left_trials),
        int(right_trials),
        int(break_every_trials),
        output_path.resolve(),
    )


def create_session_config(
    *,
    subject_id: str,
    experiment_date: str,
    description: str,
    left_trials: int,
    right_trials: int,
    break_every_trials: int = DEFAULT_BREAK_EVERY_TRIALS,
    output_dir: str,
    random_seed: int | None = None,
    experiment_mode: str = MODE_PURE_MI,
    haptic_intensity: float = DEFAULT_HAPTIC_INTENSITY,
    learning_trials: int = DEFAULT_LEARNING_TRIALS,
    teacher_model_path: str = "",
    mock_teacher: bool = False,
) -> SessionConfig:
    if experiment_mode not in EXPERIMENT_MODES:
        raise ValueError("不支持的实验模式")
    learning = experiment_mode == MODE_SELF_LEARNING
    if learning:
        if not 1 <= learning_trials <= 10_000:
            raise ValueError("自主学习 trial 数必须在 1–10000")
        if not mock_teacher:
            teacher = Path(teacher_model_path.strip()).expanduser()
            if not teacher_model_path.strip() or not teacher.is_absolute() or not teacher.is_file():
                raise ValueError("请输入存在的 teacher 模型文件绝对路径")
            teacher_model_path = str(teacher.resolve())
    if not math.isfinite(haptic_intensity) or not 0.0 <= haptic_intensity <= 1.0:
        raise ValueError("震动强度必须是 0 到 1 之间的有限数值")
    (
        clean_subject_id,
        clean_date,
        clean_description,
        clean_left,
        clean_right,
        clean_break_every,
        clean_output,
    ) = validate_form_values(
        subject_id=subject_id,
        experiment_date=experiment_date,
        description=description,
        left_trials=learning_trials if learning else left_trials,
        right_trials=0 if learning else right_trials,
        break_every_trials=break_every_trials,
        output_dir=output_dir,
    )
    return SessionConfig(
        subject_id=clean_subject_id,
        experiment_date=clean_date,
        description=clean_description,
        left_trials=0 if learning else clean_left,
        right_trials=0 if learning else clean_right,
        break_every_trials=clean_break_every,
        output_dir=clean_output,
        random_seed=secrets.randbits(63) if random_seed is None else random_seed,
        experiment_mode=experiment_mode,
        haptic_intensity=round(haptic_intensity * 100) / 100,
        learning_trials=learning_trials,
        teacher_model_path=teacher_model_path if learning else "",
    )


def build_trial_sequence(config: SessionConfig) -> list[int]:
    if config.self_learning_enabled:
        return [CLASS_NONE] * config.total_trials
    sequence = [CLASS_LEFT] * config.left_trials
    sequence.extend([CLASS_RIGHT] * config.right_trials)
    random.Random(config.random_seed).shuffle(sequence)
    return sequence


def planned_trial_events(
    class_id: int, rest_start_s: float, timing: dict,
) -> list[tuple[int, float]]:
    """按时间列出一个完整 trial 的事件。时间从采集开始计算，不计组间休息。"""
    events = [(EVENT_TRIAL_START, rest_start_s)]
    t = rest_start_s + timing["rest_seconds"]
    if timing["experiment_mode"] == MODE_SELF_LEARNING:
        events.append((EVENT_SELF_LEARNING_START, t))
    else:
        # 旧 pure_MI / tactile_MI 协议没有前置震动和重复想象字段。
        if timing.get("pre_cue_stimulation_seconds", 0):
            events.append((EVENT_STIM_START, t))
            t += timing["pre_cue_stimulation_seconds"]
            events.append((EVENT_STIM_STOP, t))
            t += timing["pre_cue_pause_seconds"]
        cue = EVENT_CUE_LEFT if class_id == CLASS_LEFT else EVENT_CUE_RIGHT
        for repeat in range(timing.get("imagery_repetitions", 1)):
            if repeat:
                events.append((EVENT_SWITCH_REST, t))
                t += timing["inter_imagery_rest_seconds"]
            events.append((cue, t))
            t += timing["cue_visible_seconds"]
            events.append((EVENT_CUE_END, t))
            t += timing["imagery_black_seconds"]
    events.append((EVENT_TRIAL_END, rest_start_s + timing["trial_seconds"]))
    return events


def first_cue_offset(timing: dict) -> float:
    """首次箭头（自主学习为控制开始）相对 trial 起点的秒数，兼容旧协议。"""
    return (
        timing["rest_seconds"]
        + timing.get("pre_cue_stimulation_seconds", 0.0)
        + timing.get("pre_cue_pause_seconds", 0.0)
    )


def build_trial_plans(
    sequence: list[int],
    break_every_trials: int = DEFAULT_BREAK_EVERY_TRIALS,
    *,
    experiment_mode: str = MODE_PURE_MI,
) -> list[TrialPlan]:
    if break_every_trials <= 0:
        raise ValueError("break_every_trials must be positive")
    plans: list[TrialPlan] = []
    learning = experiment_mode == MODE_SELF_LEARNING
    timing = protocol_dict(break_every_trials, experiment_mode=experiment_mode)
    # trial 表保留首次箭头边界，后续各段的实际边界记录在事件表。
    first_cue = first_cue_offset(timing)
    for zero_based_index, class_id in enumerate(sequence):
        if class_id not in ({CLASS_NONE} if learning else {CLASS_LEFT, CLASS_RIGHT}):
            raise ValueError(f"unsupported class id: {class_id}")
        rest_start = zero_based_index * timing["trial_seconds"]
        cue_start = rest_start + first_cue
        cue_end = cue_start + timing["cue_visible_seconds"]
        plans.append(
            TrialPlan(
                trial_id=zero_based_index + 1,
                block_id=zero_based_index // break_every_trials + 1,
                class_id=class_id,
                planned_rest_start_s=rest_start,
                planned_cue_start_s=cue_start,
                planned_cue_end_s=cue_end,
                planned_trial_end_s=rest_start + timing["trial_seconds"],
            )
        )
    return plans


def protocol_dict(
    break_every_trials: int = DEFAULT_BREAK_EVERY_TRIALS,
    *,
    experiment_mode: str = MODE_PURE_MI,
    haptic_intensity: float = DEFAULT_HAPTIC_INTENSITY,
) -> dict:
    if experiment_mode not in EXPERIMENT_MODES:
        raise ValueError("不支持的实验模式")
    pre_stim = experiment_mode == MODE_TACTILE_MI_V2
    tactile = experiment_mode == MODE_TACTILE_MI or pre_stim
    switch = experiment_mode == MODE_SWITCH_PURE_MI
    learning = experiment_mode == MODE_SELF_LEARNING
    rest, cue, black = REST_SECONDS, CUE_SECONDS, IMAGERY_BLACK_SECONDS
    if switch:
        rest, cue, black = SWITCH_REST_SECONDS, SWITCH_CUE_SECONDS, SWITCH_IMAGERY_BLACK_SECONDS
    elif learning:
        rest, cue, black = SELF_LEARNING_REST_SECONDS, 0.0, 0.0
    stim = PRE_CUE_STIMULATION_SECONDS if pre_stim else 0.0
    pause = PRE_CUE_PAUSE_SECONDS if pre_stim else 0.0
    repeats = SWITCH_REPETITIONS if switch else 1
    gap = SWITCH_INTER_REST_SECONDS if switch else 0.0
    imagery = SELF_LEARNING_TASK_SECONDS if learning else repeats * (cue + black)
    span = imagery + (repeats - 1) * gap
    stimulation_window = None
    if pre_stim:
        stimulation_window = "stim_start inclusive to stim_stop exclusive"
    elif tactile:
        stimulation_window = "cue_start inclusive to trial_end exclusive"
    slices = {
        "whole_trial": "[rest_start_sample:trial_end_sample]",
        "motor_imagery": "[cue_start_sample:trial_end_sample]",
        "arrow_visible": "[cue_start_sample:cue_end_sample]",
        "imagery_black": "[cue_end_sample:trial_end_sample]",
    }
    if pre_stim:
        slices.update(stimulation="[stim_start:stim_stop]", post_stimulation_rest="[stim_stop:cue_start_sample]")
    if switch:
        slices.update(
            motor_imagery="[segment_cue:next_rest_or_trial_end]",
            arrow_visible="[segment_cue:segment_cue_end]",
            imagery_black="[segment_cue_end:next_rest_or_trial_end]",
        )
    return {
        "experiment_mode": experiment_mode,
        "instruction": "none; subject chooses privately" if learning else "left/right visual cue",
        "trial_class_id": "-1 unknown; teacher predictions are not labels" if learning else "instruction",
        "haptic_stimulation": {
            "enabled": tactile,
            "motor_names": {str(key): value for key, value in HAPTIC_DEVICE_NAMES.items()},
            "level_uuid": HAPTIC_LEVEL_UUID,
            "high_intensity": haptic_intensity if tactile else None,
            "low_intensity": (
                round(max(0.0, haptic_intensity - HAPTIC_INTENSITY_DIFFERENCE), 2)
                if tactile else None
            ),
            "step_seconds": HAPTIC_STEP_SECONDS,
            "full_cycle_seconds": 2 * HAPTIC_STEP_SECONDS,
            "window": stimulation_window,
            "side": "ipsilateral to visual instruction",
            "test_seconds": HAPTIC_TEST_SECONDS,
            "test_pattern": "both motors at constant high intensity",
            "break_test_behavior": "freeze countdown during test; then resume",
            "synchronization": "software scheduled; BLE acknowledgement is not physical onset",
        },
        "rest_seconds": rest,
        "pre_cue_stimulation_seconds": stim,
        "pre_cue_pause_seconds": pause,
        "cue_visible_seconds": cue,
        "imagery_black_seconds": black,
        "imagery_repetitions": repeats,
        "inter_imagery_rest_seconds": gap,
        "motor_imagery_window_seconds": imagery,
        "task_span_seconds": span,
        "trial_seconds": rest + stim + pause + span,
        "preparation_seconds": PREPARATION_SECONDS,
        "break_every_trials": break_every_trials,
        "break_instruction_seconds": BREAK_INSTRUCTION_SECONDS,
        "break_countdown_seconds": BREAK_COUNTDOWN_SECONDS,
        "break_chime_remaining_seconds": BREAK_CHIME_REMAINING_SECONDS,
        "break_eeg_recording": False,
        "break_pause_behavior": (
            "pause freezes countdown; continue restarts a full countdown"
        ),
        "motor_imagery_window": (
            "each cue to next rest or trial end, excluding rests; trial cue fields refer to first cue"
            if switch else "cue_start inclusive to trial_end exclusive"
        ),
        "sample_slices": slices,
        "sample_slice_boundaries": "Use /events/table sample_index for each phase, start inclusive, end exclusive",
    }

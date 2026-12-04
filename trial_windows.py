"""按同一个 trial 的事件还原想象片段，供数据读取与续采校验共用。"""
from __future__ import annotations

import numpy as np

import config as c
from experiment import planned_trial_events, protocol_dict

_AFTER_TRIAL = (
    c.EVENT_BREAK_INSTRUCTION_START, c.EVENT_BREAK_MONITOR_START, c.EVENT_BREAK_PAUSED,
    c.EVENT_BREAK_COUNTDOWN_RESTARTED, c.EVENT_BREAK_CHIME, c.EVENT_BREAK_END,
    c.EVENT_BREAK_DEVICE_DISCONNECTED, c.EVENT_BREAK_SIGNAL_RESTORED, c.EVENT_RECORDING_ABORTED,
)


def trial_windows(
    trial, events: np.ndarray, mode: str, *, timing: dict | None = None,
) -> list[tuple[int, int, int]]:
    """返回每段的箭头起点、箭头终点和想象终点，均为文件内实际采样索引。"""
    trial_id = int(trial["trial_id"])
    if not trial["completed"]:
        raise ValueError(f"trial {trial_id} 未完成")
    if mode not in (c.MODE_TACTILE_MI_V2, c.MODE_SWITCH_PURE_MI):
        return [(int(trial["cue_start_sample"]), int(trial["cue_end_sample"]),
                 int(trial["trial_end_sample"]))]

    side = int(trial["class_id"])
    if side not in (c.CLASS_LEFT, c.CLASS_RIGHT):
        raise ValueError(f"trial {trial_id} 方向无效")
    if timing is None:
        timing = protocol_dict(experiment_mode=mode)
    expected = planned_trial_events(side, float(trial["planned_rest_start_s"]), timing)
    codes, planned = zip(*expected)
    starts = [i for i, code in enumerate(codes) if code in (c.EVENT_CUE_LEFT, c.EVENT_CUE_RIGHT)]
    if mode == c.MODE_SWITCH_PURE_MI and len(starts) != c.SWITCH_REPETITIONS:
        raise ValueError(f"trial {trial_id} 必须有三段同向运动想象")
    if mode == c.MODE_TACTILE_MI_V2 and (len(starts) != 1 or c.EVENT_STIM_STOP not in codes):
        raise ValueError(f"trial {trial_id} 缺少想象前的触觉刺激阶段")
    # 组间休息及其间的中止也沿用上一 trial 的编号，只允许出现在 trial_end 之后。
    tail = events[len(expected):]
    if np.any(events["trial_id"] != trial_id) or not np.isin(tail["event_code"], _AFTER_TRIAL).all():
        raise ValueError(f"trial {trial_id} 事件编号或顺序不一致")
    phases = events[:len(expected)]
    if (not np.array_equal(phases["event_code"], codes)
            or np.any(phases["class_id"] != side)
            or not np.allclose(phases["planned_time_s"], planned, rtol=0, atol=1e-7)):
        raise ValueError(f"trial {trial_id} 事件顺序、方向或计划时间与协议不一致")

    samples = phases["sample_index"]
    # 厂家按块推送，紧邻事件可能共享采样索引，不能用标称时长人为补点。
    for key in ("sample_index", "actual_time_s", "wall_time_s"):
        values = phases[key]
        if not np.isfinite(values).all() or values[0] < 0 or np.any(values[1:] < values[:-1]):
            raise ValueError(f"trial {trial_id} 事件边界无效：{key}")
    for boundary, index in (
        ("rest_start", 0), ("cue_start", starts[0]), ("cue_end", starts[0] + 1), ("trial_end", -1),
    ):
        if (samples[index] != trial[f"{boundary}_sample"]
                or phases[index]["actual_time_s"] != trial[f"actual_{boundary}_s"]
                or phases[index]["planned_time_s"] != trial[f"planned_{boundary}_s"]):
            raise ValueError(f"trial {trial_id} 的 {boundary} 与事件表不一致")
    # 每次箭头后依次为箭头消失、进入中间休息或整个 trial 结束。
    return [(int(samples[i]), int(samples[i + 1]), int(samples[i + 2])) for i in starts]

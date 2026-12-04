#!/usr/bin/env python3
"""读取运动想象 HDF5 会话，并可按需导出事件和 trial CSV。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from config import (
    EVENT_STIM_START, EVENT_STIM_STOP, HDF5_SCHEMA_NAME,
    MODE_SWITCH_PURE_MI, MODE_TACTILE_MI_V2,
)
from trial_windows import trial_windows


def _read_json_dataset(dataset: h5py.Dataset) -> dict:
    value = dataset[()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(value)


def load_session(path: str | Path) -> dict[str, Any]:
    """读取 [samples, channels] 原始列顺序，历史会话沿用文件内的通道标签。"""

    session_path = Path(path).expanduser().resolve()
    with h5py.File(session_path, "r") as handle:
        schema_name = str(handle.attrs.get("schema_name", ""))
        if schema_name != HDF5_SCHEMA_NAME:
            raise ValueError(
                f"unsupported schema {schema_name!r}; expected {HDF5_SCHEMA_NAME!r}"
            )
        return {
            "path": session_path,
            "status": str(handle.attrs["status"]),
            "schema_version": str(handle.attrs["schema_version"]),
            "metadata": _read_json_dataset(handle["metadata/json"]),
            "protocol": _read_json_dataset(handle["protocol/json"]),
            "raw_uv": handle["eeg/raw_uv"][:],
            "filtered_uv": handle["eeg/filtered_uv"][:] if "eeg/filtered_uv" in handle else None,
            "events": handle["events/table"][:],
            "trials": handle["trials/table"][:],
            "haptic_commands": (
                handle["haptics/commands"][:] if "haptics/commands" in handle
                else np.empty(0, dtype=[])
            ),
            "feedback": (
                handle["self_learning/feedback"][:] if "self_learning/feedback" in handle
                else np.empty(0, dtype=[])
            ),
            "feedback_config": (
                _read_json_dataset(handle["self_learning/config_json"])
                if "self_learning/config_json" in handle else None
            ),
            "quality": {
                key: _python_scalar(value)
                for key, value in handle["quality"].attrs.items()
            },
        }


def extract_trial(
    session: dict[str, Any],
    trial_id: int,
    *,
    signal: str = "raw_uv",
    window: str = "whole_trial",
    segment: int | None = None,
) -> np.ndarray:
    """按实际采样边界返回 [samples, channels]。

    switch_pure_MI 的想象、箭头或黑屏窗口需用 segment=1、2、3 选择一段。
    tactile_MI_v2 另可提取 stimulation 和 post_stimulation_rest。
    """

    if signal not in {"raw_uv", "filtered_uv"}:
        raise ValueError("signal must be raw_uv or filtered_uv")
    if session.get(signal) is None:
        raise ValueError(f"本文件未保存 {signal}，请使用 raw_uv")
    trials = session["trials"]
    matches = trials[trials["trial_id"] == trial_id]
    if len(matches) != 1:
        raise ValueError(f"trial {trial_id} does not exist")
    row = matches[0]
    protocol = session.get("protocol", {})
    recorded_mode = session.get("metadata", {}).get("experiment_mode")
    mode = protocol.get("experiment_mode", recorded_mode)
    if recorded_mode and recorded_mode != mode:
        raise ValueError("会话信息与协议中的实验模式不一致")
    if segment is not None and (mode != MODE_SWITCH_PURE_MI or window == "whole_trial"):
        raise ValueError("segment 仅用于 switch_pure_MI 的分段想象、箭头或黑屏窗口")
    if window == "whole_trial":
        start, end = int(row["rest_start_sample"]), int(row["trial_end_sample"])
    else:
        cue = int(row["cue_start_sample"])
        black = int(row["cue_end_sample"])
        stop = int(row["trial_end_sample"])
        bounds = {}
        if mode in (MODE_SWITCH_PURE_MI, MODE_TACTILE_MI_V2):
            events = session["events"]
            events = events[events["trial_id"] == trial_id]
            windows = trial_windows(row, events, mode, timing=protocol)
            if mode == MODE_SWITCH_PURE_MI:
                if type(segment) is not int or not 1 <= segment <= len(windows):
                    raise ValueError("switch_pure_MI 请指定 segment=1、2 或 3，读取完整 trial 请用 whole_trial")
                cue, black, stop = windows[segment - 1]
            else:
                stim_start = int(events["sample_index"][events["event_code"] == EVENT_STIM_START][0])
                stim_stop = int(events["sample_index"][events["event_code"] == EVENT_STIM_STOP][0])
                bounds["stimulation"] = (stim_start, stim_stop)
                bounds["post_stimulation_rest"] = (stim_stop, cue)
        bounds.update(motor_imagery=(cue, stop), arrow_visible=(cue, black), imagery_black=(black, stop))
        if window not in bounds:
            raise ValueError(f"unsupported trial window: {window}")
        start, end = bounds[window]
    if start < 0 or end < start:
        raise ValueError(f"trial {trial_id} is incomplete for window {window}")
    if end > len(session[signal]):
        raise ValueError(f"{signal} 未覆盖此 trial；旧滤波数据只保留历史前缀，请使用 raw_uv")
    return session[signal][start:end]


def export_tables_to_csv(
    session: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """把 HDF5 内的两张索引表导出为便于人工检查的 CSV。"""

    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    events_path = target / "events.csv"
    trials_path = target / "trials.csv"
    _write_structured_csv(events_path, session["events"])
    _write_structured_csv(trials_path, session["trials"])
    return events_path, trials_path


def _write_structured_csv(path: Path, table: np.ndarray) -> None:
    field_names = list(table.dtype.names or ())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(field_names)
        for row in table:
            writer.writerow([_python_scalar(row[field]) for field in field_names])


def _python_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def print_summary(session: dict[str, Any]) -> None:
    metadata = session["metadata"]
    quality = session["quality"]
    print(f"File: {session['path']}")
    print(f"Status: {session['status']}")
    print(f"Subject: {metadata['subject_id']}")
    print(f"Date: {metadata['experiment_date']}")
    print(f"Mode: {metadata.get('experiment_mode', 'pure_MI')}")
    print(f"EEG shape: {session['raw_uv'].shape}")
    if labels := session["protocol"].get("channel_labels"):
        print(f"EEG channels (file order): {', '.join(labels)}")
    print(f"Events: {len(session['events'])}")
    print(f"Trials: {len(session['trials'])}")
    if "coverage" in quality:
        print(f"Coverage: {float(quality['coverage']) * 100:.3f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_file", type=Path)
    parser.add_argument(
        "--export-csv",
        type=Path,
        metavar="DIRECTORY",
        help="可选：将 events 和 trials 表导出到指定目录",
    )
    args = parser.parse_args()

    session = load_session(args.session_file)
    print_summary(session)
    if args.export_csv is not None:
        events_path, trials_path = export_tables_to_csv(
            session,
            args.export_csv,
        )
        print(f"Exported: {events_path}")
        print(f"Exported: {trials_path}")


if __name__ == "__main__":
    main()

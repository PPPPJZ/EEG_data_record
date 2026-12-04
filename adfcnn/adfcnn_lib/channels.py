"""训练和续采共用的 H5 电极顺序检查，不加载模型或训练依赖。"""
from __future__ import annotations

from .config import CHANNEL_NAMES


def validate_channel_layout(protocol: dict, eeg) -> None:
    """检查协议中的列顺序，并核对文件中可用的电极标签和一基来源行号。"""
    if protocol.get("channel_count") != len(CHANNEL_NAMES):
        raise ValueError(f"H5 必须包含脑电帽选定的 {len(CHANNEL_NAMES)} 个通道")
    expected = list(CHANNEL_NAMES)
    if protocol.get("channel_labels") != expected:
        raise ValueError(f"H5 通道顺序必须为 {', '.join(CHANNEL_NAMES)}")

    # 简版训练文件可能只提供 protocol/json。若另有标签，不能忽略相互矛盾的记录。
    if "channel_labels" in eeg.attrs:
        labels = eeg.attrs["channel_labels"]
        if getattr(labels, "ndim", None) != 1 or [
            label.decode("utf-8") if isinstance(label, bytes) else label for label in labels
        ] != expected:
            raise ValueError("H5 /eeg 的通道顺序与 protocol/json 不一致")

    acquisition = protocol.get("acquisition", {})
    if not isinstance(acquisition, dict):
        raise ValueError("H5 acquisition 必须为对象")
    if acquisition.get("teacher_channel_labels", expected) != expected:
        raise ValueError("H5 Teacher 通道顺序与 protocol/json 不一致")
    if "source_channel_labels" not in acquisition and "selected_source_channels" not in acquisition:
        return
    source = acquisition.get("source_channel_labels")
    rows = acquisition.get("selected_source_channels")
    if (
        not isinstance(source, list)
        or acquisition.get("source_channel_count", len(source)) != len(source)
        or not all(isinstance(label, str) and label.strip() for label in source)
        or len(set(source)) != len(source)
        or not isinstance(rows, list)
        or any(type(row) is not int or not 1 <= row <= len(source) for row in rows)
        or [source[row - 1] for row in rows] != expected
    ):
        raise ValueError("H5 来源通道映射与 protocol/json 的通道顺序不一致")

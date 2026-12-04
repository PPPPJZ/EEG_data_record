"""用临时模拟会话和一个 epoch 的 CPU 训练验证采集、Teacher 与自主学习的衔接。"""
from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from app import ApplicationService, SessionForm
from config import CHANNEL_LABELS, DATA_FILENAME
from load_session import load_session


class TeacherIntegrationTest(unittest.IsolatedAsyncioTestCase):
    async def record(self, folder: Path, **options) -> dict:
        service = ApplicationService(demo=True, time_scale=0.15, teacher_device="cpu")
        await service.start()
        try:
            await service.configure_session(SessionForm(
                subject_id="INTEGRATION", experiment_date="2026-12-04",
                output_dir=str(folder), **options,
            ))
            async with asyncio.timeout(90):
                while not service.state_payload()["can_start"]:
                    if service.feedback and service.feedback.error:
                        self.fail(service.feedback.error)
                    await asyncio.sleep(0.05)
                await service.start_experiment()
                while service.stage != "complete":
                    if service.last_outcome == "incomplete":
                        self.fail(service.last_message)
                    await asyncio.sleep(0.05)
        finally:
            await service.stop()
        session = load_session(folder / DATA_FILENAME)
        self.assertEqual(session["protocol"]["channel_labels"], list(CHANNEL_LABELS))
        return session

    async def test_record_train_and_run_feedback(self):
        with tempfile.TemporaryDirectory() as temp:
            training = Path(temp) / "training"
            await self.record(training, left_trials=1, right_trials=1)
            teacher = Path(__file__).resolve().parents[1] / "adfcnn" / "teacher.py"
            await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(teacher), "--data", str(training / DATA_FILENAME),
                 "--device", "cpu", "--epochs", "1"],
                check=True, timeout=180,
            )
            session = await self.record(
                Path(temp) / "learning", experiment_mode="self_learning", learning_trials=1,
                teacher_model_path=str(training / "adfcnn_teacher.pt"),
            )
            info = session["feedback_config"]["load_info"]
            self.assertFalse(info["mock"])
            self.assertEqual(info["channel_labels"], list(CHANNEL_LABELS))
            self.assertEqual(info["preprocessing"]["channel_names"], info["channel_labels"])
            self.assertGreater(len(session["feedback"]), 0)

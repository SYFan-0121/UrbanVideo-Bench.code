"""检查无水印均匀基准的长短视频采样、单次回答与失败题续跑。"""

from contextlib import redirect_stdout
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

import run_uniform32 as baseline


class Uniform32Tests(unittest.TestCase):
    def test_sampling_preserves_raw_images_without_watermark(self):
        video = Mock()
        video.isOpened.return_value = True
        video.get.side_effect = lambda prop: 120 if prop == cv2.CAP_PROP_FRAME_COUNT else 24.0
        original = np.zeros((400, 600, 3), dtype=np.uint8)
        video.read.return_value = (True, original)
        with patch.object(baseline.cv2, "VideoCapture", return_value=video):
            frames, metadata = baseline.sample_uniform32("sample.mp4")
        expected_indices = [int(i * (119 / 31)) for i in range(32)]
        self.assertEqual(metadata["selected_indices"], expected_indices)
        self.assertEqual(len(frames), 32)
        self.assertEqual(video.read.call_count, 32)
        video.release.assert_called_once()
        _, jpeg = cv2.imencode(".jpg", original)
        self.assertEqual(frames, [base64.b64encode(jpeg).decode("utf-8")] * 32)
        self.assertFalse(metadata["watermark"])

    def test_uniform_8_and_16_frames(self):
        for n in (8, 16):
            with self.subTest(n=n):
                video = Mock()
                video.get.return_value = 120
                video.read.return_value = (True, np.zeros((10, 10, 3), dtype=np.uint8))
                with patch.object(baseline.cv2, "VideoCapture", return_value=video):
                    frames, metadata = baseline.sample_uniform32("sample.mp4", n)
                self.assertEqual(len(frames), n)
                self.assertEqual(metadata["selected_indices"][::n-1], [0, 119])
                self.assertEqual(metadata["strategy"], f"uniform_{n}_no_watermark_no_vote")

    def test_short_videos_use_every_frame_including_single_frame(self):
        for total in (1, 17, 31, 32):
            with self.subTest(total=total):
                video = Mock()
                video.isOpened.return_value = True
                video.get.return_value = total
                original = np.zeros((10, 10, 3), dtype=np.uint8)
                video.read.return_value = (True, original)
                with patch.object(baseline.cv2, "VideoCapture", return_value=video):
                    frames, metadata = baseline.sample_uniform32("short.mp4")
                self.assertEqual(len(frames), total)
                self.assertEqual(metadata["selected_indices"], list(range(total)))
                self.assertEqual(video.read.call_count, total)
                video.release.assert_called_once()

    def test_empty_or_undecodable_video_reports_decode_failure(self):
        for total, success in [(0, True), (120, False)]:
            with self.subTest(total=total, success=success):
                video = Mock()
                video.isOpened.return_value = True
                video.get.side_effect = lambda prop: total if prop == cv2.CAP_PROP_FRAME_COUNT else 24.0
                video.read.return_value = (success, None)
                with patch.object(baseline.cv2, "VideoCapture", return_value=video):
                    with self.assertRaises(ValueError):
                        baseline.sample_uniform32("sample.mp4")
                video.release.assert_called_once()

    def test_resume_retries_gaps_and_keeps_existing_answers(self):
        self.assertEqual(baseline.completed_mask(pd.DataFrame({"Output": ["Option: [G]", float("nan"), "Option: [None]"]})).tolist(),
                         [True, False, False])
        questions = pd.DataFrame({
            "video_id": ["a.mp4", "b.mp4", "c.mp4"],
            "question_category": ["Object Recall"] * 3,
            "question": ["Where?\nChoices: A. Here\nB. There"] * 3,
            "answer": ["G", "A", "B"],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            results = baseline.load_results(questions, path, False, "test-run")
            results["Output"] = ["Option: [G]", "Option: [None]", "Option: [B]"]
            baseline.save_results(results, path)
            results = baseline.load_results(questions, path, True, "test-run")
            with (
                redirect_stdout(io.StringIO()),
                patch.object(baseline, "sample_uniform32", return_value=(["frame"] * 32, {"actual_frames": 32})),
                patch.object(baseline, "answer_once", return_value=("A", "Option: [A]", {"A": -0.1, "B": -3.1})) as answer,
                patch.object(baseline, "emit_progress"),
            ):
                baseline.run_benchmark(results, path, Path(directory), Mock(), "model", "test-run")
            answer.assert_called_once()
            saved = pd.read_csv(path, index_col=0)
            self.assertEqual(saved["Output"].tolist(), ["Option: [G]", "Option: [A]", "Option: [B]"])
            self.assertEqual(saved.at[1, "RawOutput"], "Option: [A]")
            self.assertEqual(json.loads(saved.at[1, "RetrievalMeta"])["actual_frames"], 32)
            self.assertEqual(json.loads(saved.at[1, "logprob_option"])[0]["values"]["B"], -3.1)
            self.assertEqual(saved.at[1, "ImagesSent"], 32)
            with self.assertRaises(ValueError):
                baseline.load_results(questions, path, True, "another-run")
            with self.assertRaises(ValueError):
                baseline.load_results(questions, path, True, "test-run", n_frames=16)

    def test_answer_uploads_all_selected_long_and_short_video_frames_once(self):
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.content = "Option: [G]\nConfidence: [5]"
        question = "Where?\nChoices: " + "\n".join(f"{letter}. Place" for letter in "ABCDEFG")
        for count in (1, 17, 32):
            with self.subTest(count=count):
                with patch.object(baseline, "vlm_chat_completion", return_value=response) as api:
                    option, raw, _ = baseline.answer_once(Mock(), "model", "Object Recall", question, ["frame"] * count)
                self.assertEqual(option, "G")
                self.assertIn("[G]", raw)
                api.assert_called_once()
                content = api.call_args.kwargs["messages"][0]["content"]
                self.assertEqual(len(content), count + 1)
                self.assertIn("ONE letter from A to G", content[0]["text"])

    def test_serial_processing_reports_failures_and_pending_run_status(self):
        questions = pd.DataFrame({
            "video_id": ["a.mp4", "b.mp4", "c.mp4"],
            "question_category": ["Object Recall"] * 3,
            "question": ["Where?\nChoices: A. Here\nB. There"] * 3,
            "answer": ["A", "B", "A"],
        })
        events = []
        active = set()
        order = []

        def emit(payload):
            events.append(payload)
            if "qa_idx" not in payload:
                return
            qa_idx = payload["qa_idx"]
            if payload.get("status") in {"failed", "completed"}:
                active.remove(qa_idx)
            else:
                active.add(qa_idx)
            self.assertLessEqual(len(active), 1)

        def sample(video_path, n_frames):
            order.append("sample " + video_path.name)
            return ["frame"] * n_frames, {"actual_frames": n_frames}

        answers = iter([("A", "Option: [A]", None),
                        (None, "Unfinished response", None), RuntimeError("API failure")])

        def answer(*args):
            order.append("answer")
            result = next(answers)
            if isinstance(result, Exception):
                raise result
            return result

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            results = baseline.load_results(questions, path, False, "test-run", 16)
            with (redirect_stdout(io.StringIO()),
                  patch.object(baseline, "sample_uniform32", side_effect=sample),
                  patch.object(baseline, "answer_once", side_effect=answer),
                  patch.object(baseline, "emit_progress", side_effect=emit)):
                baseline.run_benchmark(results, path, Path(directory), Mock(), "model", "test-run", 16)
            self.assertEqual(order, ["sample a.mp4", "answer", "sample b.mp4", "answer", "sample c.mp4", "answer"])
            self.assertEqual(active, set())
            self.assertEqual(events[-1]["run_state"], "stopped")
            self.assertEqual(events[-1]["processed_questions"], 1)
            self.assertEqual(events[-1]["pending_questions"], 2)
            self.assertEqual(events[-1]["total_questions"], 3)


if __name__ == "__main__":
    unittest.main()

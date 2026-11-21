"""无水印均匀抽帧、单次回答基准；默认取 32 帧，可用 --n-frames 调整。

复用 latest_model_32frame_benchmark_test.py 的逐题推理、CSV 保存与续跑结构。
只解码目标帧，复用项目 Prompt、A–G 答案提取和 VLM 接口，不加载 Agentic 检索。
"""

import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

import cv2
import pandas as pd
import requests

from answers import extract_option
from prompts import build_prompt, detect_num_options
from vlm_api import create_vlm_client, option_logprobs_request, read_option_logprobs, vlm_chat_completion


N_FRAMES = 32
def strategy_name(n_frames):
    return f"uniform_{n_frames}_no_watermark_no_vote"


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "default"


def sample_uniform32(video_path, n_frames=N_FRAMES):
    """从首尾等间隔抽帧。短视频保留全部帧，不叠加水印。"""
    video = cv2.VideoCapture(str(video_path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError(f"Video contains no frames: {video_path}")
        if total <= n_frames:
            indices = list(range(total))
        else:
            step = (total - 1) / (n_frames - 1)
            indices = [int(i * step) for i in range(n_frames)]
        frames = []
        for index in indices:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = video.read()
            if not success:
                raise ValueError(f"Cannot decode frame {index}: {video_path}")
            success, buffer = cv2.imencode(".jpg", frame)
            if not success:
                raise ValueError(f"Cannot encode frame {index}: {video_path}")
            frames.append(base64.b64encode(buffer).decode("utf-8"))
        return frames, {
            "strategy": strategy_name(n_frames), "target_frames": n_frames, "actual_frames": len(frames),
            "window": [0.0, 1.0], "start_ratio": 0.0, "end_ratio": 1.0,
            "selected_indices": indices, "total_frames": total,
            "watermark": False,
        }
    finally:
        video.release()


def answer_once(client, model, category, question, frames, collect_logprobs=False, max_tokens=256):
    num_options = detect_num_options(question)
    content = [{"type": "text", "text": build_prompt(category, question, num_options)}]
    content.extend({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame}"}} for frame in frames)
    logprob_request = option_logprobs_request(client, num_options) if collect_logprobs else {}
    response = vlm_chat_completion(client, model, messages=[{"role": "user", "content": content}], timeout=120,
                                   max_tokens=max_tokens,
                                   **logprob_request)
    choice = response.choices[0]
    raw = choice.message.content
    generation = {"max_tokens": max_tokens, "finish_reason": choice.finish_reason,
                  "completion_tokens": response.usage.completion_tokens if response.usage else None}
    return extract_option(raw, num_options), raw, read_option_logprobs(response), generation


def completed_mask(results):
    """按有效答案跳过已完成题目，不用最后一行推断进度，避免遗漏失败题。"""
    return results["Output"].fillna("").map(extract_option).notna()


def validate_results(questions, results, run_id, n_frames):
    """来源结果和续跑结果共用入口校验，拒绝混入其他题库或抽帧策略。"""
    keys = ["video_id", "question_category", "question", "answer"]
    if not results.index.equals(questions.index) or not results[keys].equals(questions[keys]):
        raise ValueError("Resume dataset differs from the original questions")
    if "RetrievalStrategy" not in results or "RunID" not in results:
        raise ValueError("Resume file does not identify a uniform experiment")
    if not results["RetrievalStrategy"].dropna().eq(strategy_name(n_frames)).all() or not results["RunID"].dropna().eq(run_id).all():
        raise ValueError("Resume file belongs to a different strategy or RUN_ID")


def select_retry_questions(questions, source_path, n_frames):
    """只选来源 CSV 的无效答案题，保留原题号，原文件始终只读。"""
    source = pd.read_csv(source_path, index_col=0)
    run_ids = source["RunID"].dropna().unique()
    if len(run_ids) != 1:
        raise ValueError("Retry source must identify exactly one RUN_ID")
    source_run_id = str(run_ids[0])
    validate_results(questions, source, source_run_id, n_frames)
    return questions.loc[~completed_mask(source)].copy(), source_run_id


def load_results(questions, result_path, resume, run_id, n_frames=N_FRAMES, max_tokens=256, source_run_id=None):
    """续跑仅跳过有效答案，并核对输出预算，防止同一结果混入不同推理条件。"""
    strategy = strategy_name(n_frames)
    if not resume:
        if result_path.exists():
            raise FileExistsError(f"Result already exists; use --resume or another RUN_ID: {result_path}")
        results = questions.copy()
    else:
        results = pd.read_csv(result_path, index_col=0)
        validate_results(questions, results, run_id, n_frames)
        # 旧均匀基准沿用原 256 上限；更换预算必须创建独立实验。
        budget = results["MaxTokens"] if "MaxTokens" in results else pd.Series(256, index=results.index)
        source = results["SourceRunID"].fillna("") if "SourceRunID" in results else pd.Series("", index=results.index)
        if not budget.eq(max_tokens).all() or not source.eq(source_run_id or "").all():
            raise ValueError("Resume token budget or source differs; create a separate retry run")
    defaults = {"Output": None, "RawOutput": None, "RetrievalStrategy": strategy,
                "RetrievalMeta": None, "RunID": run_id, "Error": None, "logprob_option": None,
                "SourceRunID": source_run_id, "FinishReason": None}
    if "MaxTokens" not in results:
        results["MaxTokens"] = max_tokens
    if "LogprobEnabled" not in results:
        results["LogprobEnabled"] = not resume
    for name in ("STRIVE", "ImagesSent", "ElapsedSeconds", "CompletionTokens"):
        if name not in results:
            results[name] = float("nan")
    for name, default in defaults.items():
        if name not in results:
            results[name] = default
    # CSV 全空列通常被 pandas 读为 float；这些列后续写入文本，入口统一转换一次。
    text_columns = list(defaults)
    results[text_columns] = results[text_columns].astype(object)
    return results


def save_results(results, path):
    """同目录临时文件原子替换，避免中断时留下半写入的 CSV。"""
    temporary = path.with_suffix(".csv.tmp")
    results.to_csv(temporary)
    temporary.replace(path)


def emit_progress(payload):
    """看板不可用时不影响主实验；只处理网络请求异常。"""
    url = os.environ.get("DASHBOARD_UPDATE_URL", "http://127.0.0.1:5000/update")
    try:
        response = requests.post(url, json=payload, timeout=5)
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"[dashboard] update skipped: {error}", flush=True)


def run_benchmark(results, result_path, video_dir, client, model, run_id, n_frames=N_FRAMES, max_tokens=256):
    strategy = strategy_name(n_frames)
    collect_logprobs = bool(results["LogprobEnabled"].iloc[0])
    done = completed_mask(results)
    processed = int(done.sum())
    correct = int(results.loc[done, "Output"].map(extract_option).eq(results.loc[done, "answer"]).sum())
    pending = results.index[~done].tolist()

    def run_status(state):
        # 完成数来自 CSV 的有效答案；失败题不算完成，也不留在活动队列。
        return {"run_state": state, "total_questions": len(results),
                "processed_questions": processed, "pending_questions": len(results) - processed}

    emit_progress({"run_id": run_id, **run_status("running")})
    print(f"Uniform baseline: up to {n_frames} frames; all frames for short videos; no watermark; one answer call; max_tokens={max_tokens}; pending={len(pending)}", flush=True)
    for index in pending:
        row = results.loc[index]
        video_path = video_dir / str(row["video_id"])
        payload = {
            "run_id": run_id, "qa_idx": int(index), "video_id": str(row["video_id"]),
            "video_path": str(video_path.resolve()), "category": row["question_category"],
            "question": row["question"], "correct_answer": row["answer"],
            "retrieval_strategy": strategy, "total_processed": processed, "correct_count": correct,
            "accuracy": correct / processed if processed else 0,
            **run_status("running"),
        }
        print(f"[QA #{index}] {row['question_category']} | {row['video_id']} | {strategy}", flush=True)
        started = time.perf_counter()
        images_sent = 0
        emit_progress({**payload, "stage": f"均匀抽取至多 {n_frames} 帧，短视频取全部帧，不加水印"})
        try:
            frames, retrieval = sample_uniform32(video_path, n_frames)
            emit_progress({**payload, "stage": f"已抽取 {len(frames)} 帧，等待模型回答", "frames": frames})
            images_sent = len(frames)
            option, raw, logprobs, generation = answer_once(client, model, row["question_category"], row["question"],
                                                           frames, collect_logprobs, max_tokens)
        except Exception as error:
            # 单题失败继续后续题；失败原因保留在 CSV，续跑时重新处理该题。
            results.at[index, "Error"] = str(error)
            print(f"[QA #{index}] FAILED: {error}", flush=True)
            emit_progress({**payload, "status": "failed", "error": str(error)})
        else:
            results.at[index, "Output"] = f"Option: [{option}]"
            results.at[index, "RawOutput"] = raw
            results.at[index, "RetrievalStrategy"] = strategy
            results.at[index, "RetrievalMeta"] = json.dumps(retrieval)
            scores = [{"round": 1, "vote": 1, "answer": option, "values": logprobs}] if collect_logprobs else []
            if collect_logprobs:
                results.at[index, "logprob_option"] = json.dumps(scores)
            results.at[index, "RunID"] = run_id
            error = None if option else ("Output truncated at token limit" if generation["finish_reason"] == "length" else "No valid answer extracted")
            results.at[index, "Error"] = error
            results.at[index, "MaxTokens"] = max_tokens
            results.at[index, "CompletionTokens"] = generation["completion_tokens"]
            results.at[index, "FinishReason"] = generation["finish_reason"]
            if option:
                processed += 1
                correct += int(option == row["answer"])
            print(f"[QA #{index}] answer={option}; processed={processed}; correct={correct}", flush=True)
            emit_progress({**payload, "model_answer": option, "frames": frames, "retrieval": retrieval,
                           "logprob_option": scores, "generation": generation, "error": error,
                           "status": "completed" if option else "failed",
                           "total_processed": processed, "correct_count": correct,
                           "accuracy": correct / processed if processed else 0, "retry_count": 0,
                           **run_status("running")})
        results.at[index, "ImagesSent"] = images_sent
        results.at[index, "ElapsedSeconds"] = round(time.perf_counter() - started, 3)
        save_results(results, result_path)
    state = "completed" if processed == len(results) else "stopped"
    emit_progress({"run_id": run_id, **run_status(state)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=os.environ.get("RUN_ID"))
    parser.add_argument("--resume", action="store_true", default=os.environ.get("RUN_MODE") == "resume")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--result-dir", type=Path, default=Path("result"))
    parser.add_argument("--n-frames", type=int, default=N_FRAMES, metavar="N", help="Frame budget, 2–64 (default: 32)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Output token limit, 1–1024 (default: 256)")
    parser.add_argument("--retry-from", type=Path, help="Read failed questions from an original CSV into a separate run")
    args = parser.parse_args()
    if not 2 <= args.n_frames <= 64:
        parser.error("--n-frames must be between 2 and 64")
    if not 1 <= args.max_tokens <= 1024:
        parser.error("--max-tokens must be between 1 and 1024")
    run_id = safe_name(args.run_id or f"uniform{args.n_frames}_{datetime.now():%Y%m%d_%H%M%S}")
    questions = pd.read_parquet(args.data_dir / "MCQ.parquet")
    required = {"video_id", "question_category", "question", "answer"}
    if not required.issubset(questions.columns) or questions[list(required)].isna().any().any():
        raise ValueError("Question dataset requires nonempty video_id, question_category, question and answer")
    source_run_id = None
    if args.retry_from:
        questions, source_run_id = select_retry_questions(questions, args.retry_from, args.n_frames)
        if run_id == source_run_id:
            parser.error("--retry-from requires a new RUN_ID to preserve the original experiment")
    if questions.empty:
        print("No pending questions; nothing to run", flush=True)
        return
    client, model, provider = create_vlm_client()
    args.result_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.result_dir / f"{safe_name(model)}_{run_id}_output.csv"
    results = load_results(questions, result_path, args.resume, run_id, args.n_frames, args.max_tokens, source_run_id)
    (args.result_dir / "last_run_id.txt").write_text(run_id + "\n", encoding="ascii")
    print(f"RUN_ID={run_id}\nProvider={provider}; model={model}\nResult CSV={result_path}", flush=True)
    save_results(results, result_path)
    started = time.monotonic()
    run_benchmark(results, result_path, args.data_dir / "videos", client, model, run_id, args.n_frames, args.max_tokens)
    print(f"Finished in {time.monotonic() - started:.1f}s; valid answers={int(completed_mask(results).sum())}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()

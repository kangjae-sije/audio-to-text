"""명령줄 진입점: `uv run audio-to-text`."""

import argparse
import shutil
import sys
from pathlib import Path

from .files import find_jobs
from .runner import run
from .transcriber import DEFAULT_MODEL, prepare_model

# Apple M5 실측(10분×4개): 1개 108s, 2개 129s. GPU 하나를 1개 프로세스가 이미 포화시킨다.
# 다른 칩·모델에서는 -w로 다시 재보고 정한다.
DEFAULT_WORKERS = 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe every audio file in a directory on the local GPU.")
    parser.add_argument("-i", "--input", type=Path, default=Path(".audios"), help="audio directory (default: .audios)")
    parser.add_argument("-o", "--output", type=Path, default=Path("transcripts"), help="transcript directory (default: transcripts)")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"HF repo or local path of an MLX Whisper model (default: {DEFAULT_MODEL})")
    parser.add_argument("-l", "--language", default=None, help="language code such as ko or en (default: auto-detect per file)")
    parser.add_argument("-w", "--workers", type=int, default=DEFAULT_WORKERS, help=f"parallel worker processes, each loads its own model (default: {DEFAULT_WORKERS})")
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"input directory not found: {args.input}")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required to decode audio: brew install ffmpeg")

    jobs = find_jobs(args.input, args.output)
    todo = [(src, dst) for src, dst in jobs if not dst.exists()]
    print(f"{len(jobs)} audio files, {len(jobs) - len(todo)} already transcribed, {len(todo)} to go")
    if not todo:
        return

    model_path = prepare_model(args.model)
    workers = min(args.workers, len(todo))
    print(f"model: {args.model} | workers: {workers} | output: {args.output}", flush=True)
    failed = run(todo, model_path, args.language, workers)
    print(f"done: {len(todo) - failed} ok, {failed} failed")
    sys.exit(1 if failed else 0)

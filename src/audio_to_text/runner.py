"""전사 작업들을 GPU를 공유하는 워커 프로세스들에서 병렬로 실행한다."""

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .files import Job
from .transcriber import transcribe_file


def run(jobs: list[Job], model_path: str, language: str | None, workers: int) -> int:
    """모든 작업을 전사한다. 한 파일이 실패해도 나머지는 계속한다. 실패 개수를 반환한다."""
    started = time.monotonic()
    failed = 0
    # spawn: 워커마다 새 인터프리터를 띄워 각자 Metal 컨텍스트와 모델 사본을 갖게 한다.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(transcribe_file, src, dst, model_path, language): (src, dst) for src, dst in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            src, dst = futures[future]
            elapsed = time.monotonic() - started
            try:
                lang = future.result()
                print(f"[{done}/{len(jobs)} {elapsed:6.0f}s] OK   {src.name} -> {dst} ({lang})", flush=True)
            except Exception as e:  # 기록만 하고 계속한다. 다시 실행하면 결과가 없는 파일만 재시도한다
                failed += 1
                # ffmpeg 오류는 배너 전체가 담겨 길다. 실제 원인이 있는 마지막 줄만 보여준다.
                reason = (str(e).strip().splitlines() or [""])[-1]
                print(f"[{done}/{len(jobs)} {elapsed:6.0f}s] FAIL {src.name}: {type(e).__name__}: {reason}", flush=True)
    return failed

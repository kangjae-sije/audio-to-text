"""모델 다운로드와 파일 1개 전사 (워커 프로세스 안에서 실행된다)."""

from pathlib import Path

import mlx_whisper
from huggingface_hub import snapshot_download

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


def prepare_model(repo: str) -> str:
    """메인 프로세스에서 한 번만 다운로드한다. 워커는 이 로컬 경로에서 네트워크 없이 로드한다."""
    return repo if Path(repo).exists() else snapshot_download(repo_id=repo)


def transcribe_file(src: Path, dst: Path, model_path: str, language: str | None) -> str:
    """src를 전사해 dst에 쓴다(세그먼트당 한 줄). 감지되었거나 지정된 언어 코드를 반환한다."""
    print(f"start {src.name}", flush=True)  # 긴 파일 진행 상황과, 워커가 죽었을 때 원인 파일을 알 수 있게 한다
    # mlx_whisper가 프로세스별로 모델을 캐시하므로 워커마다 모델은 한 번만 로드된다.
    result = mlx_whisper.transcribe(
        str(src),
        path_or_hf_repo=model_path,
        language=language,
        # 음악·무음이 섞인 긴 강의에서 같은 문장을 반복하는 루프에 빠지지 않게 한다.
        condition_on_previous_text=False,
        # 음악 구간에서 지어낸 문장을 대부분 걸러낸다(샘플: 18줄 -> 6줄). 대신 디코딩이 약 2배 느려진다.
        word_timestamps=True,
        hallucination_silence_threshold=2.0,
    )
    text = "\n".join(s["text"].strip() for s in result["segments"] if s["text"].strip())

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")  # 중간에 죽어도 완료된 것처럼 보이는 반쪽 파일을 남기지 않는다
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(dst)
    return result["language"]

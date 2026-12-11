"""오디오 파일을 찾고, 각 파일의 전사 결과 경로를 정한다."""

from pathlib import Path

# 모두 ffmpeg가 디코딩할 수 있다. 영상 컨테이너는 오디오 트랙만 사용한다.
AUDIO_EXTENSIONS = {
    ".mp3", ".mp4", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac",
    ".wma", ".aiff", ".aif", ".webm", ".mkv", ".mov",
}

Job = tuple[Path, Path]  # (오디오 파일, 전사 결과 파일)


def find_jobs(input_dir: Path, output_dir: Path) -> list[Job]:
    """input_dir 하위(재귀)의 오디오 파일 목록. 긴 파일이 먼저 시작되도록 큰 파일부터 정렬한다."""
    audios = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        # ._a.mp3(macOS 메타데이터)나 .Trashes/ 같은 숨김 경로는 오디오가 아니다.
        and not any(part.startswith(".") for part in p.relative_to(input_dir).parts)
    ]
    audios.sort(key=lambda p: p.stat().st_size, reverse=True)
    # 원래 확장자를 남겨(a.mp3 -> a.mp3.txt) a.mp3와 a.wav의 결과가 서로 덮어쓰지 않게 한다.
    return [(p, output_dir / p.relative_to(input_dir).parent / f"{p.name}.txt") for p in audios]

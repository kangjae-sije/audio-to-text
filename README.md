# Audio to Text

`audios/` 하위의 오디오·영상 파일(mp3, mp4, wav, m4a, flac …)을 Apple Silicon GPU에서
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)(`whisper-large-v3-turbo`)로 로컬 전사합니다.

## 준비

전사할 파일을 `audios/`에 넣습니다(하위 폴더 가능). 폴더는 `.gitkeep`으로 저장소에 포함돼 있고,
안에 넣은 음원은 `.gitignore`로 제외돼 커밋되지 않습니다. 다른 폴더를 쓰려면 `-i <경로>`를 주세요.

```sh
brew install ffmpeg   # 오디오 디코딩에 필요
uv sync
```

## 실행

```sh
uv run audio-to-text                    # audios/ -> transcripts/ (한국어)
caffeinate -i uv run audio-to-text      # 몇 시간 걸리는 전체 실행 중 Mac이 잠들지 않게
uv run audio-to-text -l en              # 다른 언어. -l auto는 파일마다 자동 감지
uv run audio-to-text -h                 # 옵션 보기
```

- 결과: `transcripts/<원래 경로>/<파일명>.<확장자>.txt` (세그먼트당 한 줄)
- 이미 결과가 있는 파일은 건너뜁니다. 다시 전사하려면 해당 `.txt`를 지우고 실행하세요.
- 한 파일이 실패해도 나머지는 계속 진행하고, 실패가 있으면 종료 코드 1을 반환합니다.
- 기본 언어는 `ko`입니다. `-l auto`는 파일 앞 30초로 감지하는데, 음악으로 시작하는 강의가 영어로 오감지돼 결과가 망가진 적이 있습니다.
- Ctrl+C: 즉시 멈춥니다. 처리 중이던 파일은 다음 실행 때 다시 전사됩니다.

## 병렬 처리(`-w`)

워커 프로세스마다 모델을 하나씩 로드해 GPU를 공유합니다. Apple M5 실측(10분 클립 4개)에서는
1개 108초, 2개 129초로 **프로세스 1개가 이미 GPU를 포화**시켜 기본값은 1입니다.
다른 칩이나 더 작은 모델(`-m`)을 쓸 때는 `-w 2`, `-w 4`로 재보고 정하세요.

## 테스트

```sh
uv run python -m unittest discover -s tests
```

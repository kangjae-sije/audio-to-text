import tempfile
import unittest
from pathlib import Path

from audio_to_text.files import find_jobs


class FindJobsTest(unittest.TestCase):
    def test_finds_audio_recursively_largest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp, "in"), Path(tmp, "out")
            (src / "sub").mkdir(parents=True)
            (src / "a.mp3").write_bytes(b"x")
            (src / "a.wav").write_bytes(b"xx")
            (src / "sub" / "b.MP4").write_bytes(b"xxx")
            (src / "notes.txt").write_bytes(b"xxxx")  # 오디오 아님
            (src / "._a.mp3").write_bytes(b"xxxxx")  # macOS 메타데이터 파일
            (src / ".Trashes").mkdir()
            (src / ".Trashes" / "c.mp3").write_bytes(b"xxxxxx")  # 숨김 폴더 안의 파일

            jobs = find_jobs(src, out)

            self.assertEqual(
                jobs,
                [
                    (src / "sub" / "b.MP4", out / "sub" / "b.MP4.txt"),
                    (src / "a.wav", out / "a.wav.txt"),
                    (src / "a.mp3", out / "a.mp3.txt"),
                ],
            )


if __name__ == "__main__":
    unittest.main()

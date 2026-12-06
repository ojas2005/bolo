"""macOS-only local demo voice behind the provider-independent Tts contract."""

import asyncio
import wave
from collections.abc import AsyncGenerator
from pathlib import Path
from tempfile import TemporaryDirectory


class MacSayTts:
    # Roman-script replies use English spellings: Rishi (en_IN) is the initial
    # default for those; Lekha (hi_IN) is also selectable for Hindi-script speech.
    # Both were tried on the same romanised reply; naturalness needs a human ear.
    def __init__(self, voice: str = "Rishi") -> None:
        self.voice = voice

    async def synthesize(self, text: str) -> AsyncGenerator[bytes]:
        with TemporaryDirectory(prefix="bolo-say-") as directory:
            path = Path(directory) / "speech.wav"
            process = await asyncio.create_subprocess_exec(
                "say",
                "-v",
                self.voice,
                "-o",
                str(path),
                "--file-format=WAVE",
                "--data-format=LEI16@16000",
                "--channels=1",
                "--",
                text,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, error = await process.communicate()
                if process.returncode:
                    raise RuntimeError(f"say failed: {error.decode().strip()}")
                pcm = await asyncio.to_thread(_read_pcm, path)
                for offset in range(0, len(pcm), 640):
                    yield pcm[offset : offset + 640].ljust(640, b"\0")
            finally:
                if process.returncode is None:
                    process.kill()
                await process.wait()


def _read_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("say did not produce 16 kHz mono 16-bit PCM")
        return wav.readframes(wav.getnframes())

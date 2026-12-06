"""Stateful WebRTC noise suppression for one caller's 16 kHz PCM stream."""

from livekit import rtc


class Denoiser:
    def __init__(self) -> None:
        self._apm = rtc.AudioProcessingModule(noise_suppression=True, high_pass_filter=True)

    def process(self, frame: bytes) -> bytes:
        """Process one 20 ms mono s16le frame as two consecutive 10 ms APM frames."""
        if len(frame) != 640:
            raise ValueError("expected one 640-byte (20 ms, 16 kHz mono s16le) frame")
        output = bytearray()
        for offset in (0, 320):
            chunk = rtc.AudioFrame(bytearray(frame[offset : offset + 320]), 16000, 1, 160)
            self._apm.process_stream(chunk)
            output.extend(chunk.data.cast("B"))
        return bytes(output)

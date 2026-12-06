import numpy as np
import pytest

from bolo.pipeline.denoise import Denoiser


def test_denoiser_preserves_frames_and_reduces_white_noise():
    noise = np.random.default_rng(30).normal(0, 3000, 16000 * 3).astype("<i2")
    denoiser = Denoiser()
    frames = [denoiser.process(noise[i : i + 320].tobytes()) for i in range(0, len(noise), 320)]
    assert all(isinstance(frame, bytes) and len(frame) == 640 for frame in frames)
    output = np.frombuffer(b"".join(frames), dtype="<i2").astype(float)
    # Allow one second for the stateful noise estimator to settle.
    assert np.sqrt(np.mean(output[16000:] ** 2)) < 0.5 * np.sqrt(
        np.mean(noise[16000:].astype(float) ** 2)
    )


def test_denoiser_processes_two_ordered_ten_ms_frames(monkeypatch):
    calls = []

    class Apm:
        def __init__(self, **kwargs):
            assert kwargs == {"noise_suppression": True, "high_pass_filter": True}

        def process_stream(self, frame):
            assert (frame.sample_rate, frame.num_channels, frame.samples_per_channel) == (
                16000,
                1,
                160,
            )
            calls.append(bytes(frame.data))
            frame.data[0] = 123

    monkeypatch.setattr("bolo.pipeline.denoise.rtc.AudioProcessingModule", Apm)
    frame = bytes(320) + bytes([1]) * 320
    output = Denoiser().process(frame)
    assert calls == [frame[:320], frame[320:]]
    assert output == b"\x7b\x00" + frame[2:320] + b"\x7b\x00" + frame[322:]


@pytest.mark.parametrize("size", [0, 319, 320, 639, 641, 1280])
def test_denoiser_rejects_incomplete_or_multiple_frames(size):
    with pytest.raises(ValueError, match="640-byte"):
        Denoiser().process(bytes(size))

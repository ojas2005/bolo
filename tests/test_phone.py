import numpy as np
import pytest

from eval.testset.phone import mulaw_decode, mulaw_encode, phone_path


@pytest.mark.parametrize("length", [0, 1, 2, 319, 320, 321, 16000, 16001])
def test_phone_preserves_length_dtype_and_range(length):
    audio = np.random.default_rng(30).uniform(-1, 1, length).astype(np.float32)
    output = phone_path(audio)
    assert output.shape == audio.shape
    assert output.dtype == np.float32
    assert np.all(np.isfinite(output)) and np.all(np.abs(output) <= 1)


def test_phone_sine_remains_correlated_but_is_lossy():
    audio = (0.5 * np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000)).astype(np.float32)
    output = phone_path(audio)
    assert not np.array_equal(output, audio)
    assert np.corrcoef(audio, output)[0, 1] > 0.99


@pytest.mark.parametrize("frequency,minimum,maximum", [(3500, 0.9, 1.1), (6000, 0, 0.01)])
def test_phone_bandlimits_before_downsampling(frequency, minimum, maximum):
    audio = (0.5 * np.sin(2 * np.pi * frequency * np.arange(16000) / 16000)).astype(np.float32)
    output = phone_path(audio)
    # Exclude the clip boundary transient; measure all output energy, including aliases.
    ratio = np.sqrt(np.mean(output[320:-320] ** 2) / np.mean(audio[320:-320] ** 2))
    assert minimum <= ratio <= maximum


def test_mulaw_wire_values_and_roundtrip_error():
    pcm = np.array([-32768, -1000, -132, -8, 0, 8, 132, 1000, 32767], dtype=np.int16)
    expected = np.array([0x00, 0x4E, 0x6F, 0x7E, 0xFF, 0xFE, 0xEF, 0xCE, 0x80], dtype=np.uint8)
    np.testing.assert_array_equal(mulaw_encode(pcm), expected)
    np.testing.assert_array_equal(
        mulaw_decode(expected), [-32124, -988, -132, -8, 0, 8, 132, 988, 32124]
    )
    full_range = np.arange(-32768, 32768).astype(np.int16)
    error = mulaw_decode(mulaw_encode(full_range)).astype(float) - full_range
    assert np.max(np.abs(error)) / 32768 < 0.02
    assert np.sqrt(np.mean(error**2)) / 32768 < 0.01


@pytest.mark.parametrize("audio", [np.zeros((2, 2)), np.array([np.nan]), np.array([1.1])])
def test_phone_rejects_invalid_audio(audio):
    with pytest.raises(ValueError, match="finite mono"):
        phone_path(audio)

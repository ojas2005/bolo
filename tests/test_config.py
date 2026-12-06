import pytest

from bolo.config import Settings


def test_reads_env_and_hides_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOLO_SARVAM_API_KEY", "sk-test-123")
    s = Settings(_env_file=None)
    assert s.sarvam_api_key is not None
    assert s.sarvam_api_key.get_secret_value() == "sk-test-123"
    assert "sk-test-123" not in repr(s)


def test_noise_suppression_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BOLO_NOISE_SUPPRESSION", raising=False)
    assert Settings(_env_file=None).noise_suppression is False
    monkeypatch.setenv("BOLO_NOISE_SUPPRESSION", "true")
    assert Settings(_env_file=None).noise_suppression is True

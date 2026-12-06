"""Runtime settings. Secrets come only from the environment or a local, gitignored .env."""

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BOLO_", env_file=".env", extra="ignore")

    livekit_url: str | None = None
    livekit_api_key: SecretStr | None = None
    livekit_api_secret: SecretStr | None = None
    sarvam_api_key: SecretStr | None = None
    sarvam_stt_mode: str = "translit"
    deepgram_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = None
    database_url: str = "postgresql://localhost/bolo"
    shop_url: str = "http://127.0.0.1:8000"
    catalog_hints: bool = False  # BL-20: catalog matches beside each caller turn
    noise_suppression: bool = False
    shop_api_token: SecretStr | None = None

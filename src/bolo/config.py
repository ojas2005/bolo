"""Runtime settings. Secrets come only from the environment or a local, gitignored .env."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BOLO_", env_file=".env", extra="ignore")

    livekit_url: str = "ws://localhost:7880"
    livekit_api_key: SecretStr | None = None
    livekit_api_secret: SecretStr | None = None
    sarvam_api_key: SecretStr | None = None
    deepgram_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    database_url: str = "postgresql://localhost/bolo"
    shop_api_token: SecretStr | None = None

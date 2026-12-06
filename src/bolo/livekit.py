"""Shared credentials for browser callers and the local echo participant."""

from datetime import timedelta

from livekit import api

from bolo.config import Settings


def room_token(settings: Settings, room: str, identity: str) -> tuple[str, str]:
    if not (
        settings.livekit_url
        and settings.livekit_api_key
        and settings.livekit_api_secret
        and settings.livekit_api_key.get_secret_value()
        and settings.livekit_api_secret.get_secret_value()
    ):
        raise ValueError(
            "LiveKit is not configured: set BOLO_LIVEKIT_URL, BOLO_LIVEKIT_API_KEY "
            "and BOLO_LIVEKIT_API_SECRET"
        )
    token = (
        api.AccessToken(
            settings.livekit_api_key.get_secret_value(),
            settings.livekit_api_secret.get_secret_value(),
        )
        .with_identity(identity)
        .with_ttl(timedelta(hours=1))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=False,
            )
        )
        .to_jwt()
    )
    return settings.livekit_url, token

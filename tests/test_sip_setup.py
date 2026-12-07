from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from livekit import api, rtc

from bolo import phone_worker
from bolo.sip_setup import AGENT_NAME, ROOM_PREFIX, SipPlan, ensure_route


class FakeSip:
    def __init__(self) -> None:
        self.trunks: list[api.SIPInboundTrunkInfo] = []
        self.rules: list[api.SIPDispatchRuleInfo] = []
        self.trunk_creates = 0
        self.rule_creates = 0

    async def list_inbound_trunk(
        self, request: api.ListSIPInboundTrunkRequest
    ) -> api.ListSIPInboundTrunkResponse:
        return api.ListSIPInboundTrunkResponse(
            items=[t for t in self.trunks if set(t.numbers) & set(request.numbers)]
        )

    async def create_inbound_trunk(
        self, request: api.CreateSIPInboundTrunkRequest
    ) -> api.SIPInboundTrunkInfo:
        self.trunk_creates += 1
        trunk = api.SIPInboundTrunkInfo(sip_trunk_id="ST_bolo")
        trunk.CopyFrom(request.trunk)
        trunk.sip_trunk_id = "ST_bolo"
        self.trunks.append(trunk)
        return trunk

    async def list_dispatch_rule(
        self, request: api.ListSIPDispatchRuleRequest
    ) -> api.ListSIPDispatchRuleResponse:
        return api.ListSIPDispatchRuleResponse(
            items=[r for r in self.rules if set(r.trunk_ids) & set(request.trunk_ids)]
        )

    async def create_dispatch_rule(
        self, request: api.CreateSIPDispatchRuleRequest
    ) -> api.SIPDispatchRuleInfo:
        self.rule_creates += 1
        rule = api.SIPDispatchRuleInfo(
            sip_dispatch_rule_id="SD_bolo",
            name=request.name,
            trunk_ids=request.trunk_ids,
            rule=request.rule,
            room_config=request.room_config,
        )
        self.rules.append(rule)
        return rule


def test_sip_plan_requires_indian_number_and_trunk_restriction() -> None:
    with pytest.raises(ValueError, match="Indian"):
        SipPlan("plivo", "+15551234567", ("192.0.2.0/24",))
    with pytest.raises(ValueError, match="restrict"):
        SipPlan("plivo", "+911123456789")
    with pytest.raises(ValueError, match="together"):
        SipPlan("plivo", "+911123456789", auth_username="user")
    with pytest.raises(ValueError):
        SipPlan("plivo", "+911123456789", ("not-an-ip",))


async def test_route_is_isolated_scoped_and_idempotent() -> None:
    sip = FakeSip()
    plan = SipPlan("plivo", "+911123456789", ("192.0.2.0/24",))
    assert await ensure_route(sip, plan) == ("ST_bolo", "SD_bolo")
    assert await ensure_route(sip, plan) == ("ST_bolo", "SD_bolo")
    assert (sip.trunk_creates, sip.rule_creates) == (1, 1)
    assert list(sip.trunks[0].numbers) == [plan.number]
    assert list(sip.trunks[0].allowed_addresses) == ["192.0.2.0/24"]
    rule = sip.rules[0]
    assert list(rule.trunk_ids) == ["ST_bolo"]
    assert rule.rule.dispatch_rule_callee.room_prefix == ROOM_PREFIX
    assert rule.rule.dispatch_rule_callee.randomize is True
    assert [a.agent_name for a in rule.room_config.agents] == [AGENT_NAME]
    assert rule.hide_phone_number is False


async def test_existing_other_trunk_is_not_changed() -> None:
    sip = FakeSip()
    sip.trunks.append(
        api.SIPInboundTrunkInfo(
            sip_trunk_id="ST_other", name="another app", numbers=["+911123456789"]
        )
    )
    with pytest.raises(RuntimeError, match="different settings"):
        await ensure_route(sip, SipPlan("exotel", "+911123456789", ("192.0.2.1",)))
    assert (sip.trunk_creates, sip.rule_creates) == (0, 0)


@pytest.mark.parametrize("raw", ["+919876543210", "9876543210", "919876543210"])
def test_sip_caller_uses_real_mobile_number(raw: str) -> None:
    participant = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        attributes={"sip.phoneNumber": raw},
    )
    assert phone_worker.caller_phone(participant) == "+919876543210"


def test_hidden_or_nonmobile_caller_id_is_rejected() -> None:
    participant = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP, attributes={}
    )
    with pytest.raises(ValueError, match="visible Indian mobile"):
        phone_worker.caller_phone(participant)


async def test_worker_routes_sip_call_through_existing_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = phone_worker.Settings(
        _env_file=None,
        groq_api_key="groq-test",
        sarvam_api_key="sarvam-test",
        shop_api_token="shop-test",
    )
    monkeypatch.setattr(phone_worker, "Settings", lambda: settings)
    llm = SimpleNamespace(aclose=AsyncMock())
    tts = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr(phone_worker.GroqProvider, "from_key", lambda *a, **k: llm)
    monkeypatch.setattr(phone_worker, "SarvamTts", lambda *_: tts)
    monkeypatch.setattr(phone_worker, "warm_up", AsyncMock(return_value=None))
    call = AsyncMock()
    monkeypatch.setattr(phone_worker, "_call", call)
    participant = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        identity="sip-1",
        attributes={"sip.phoneNumber": "+919876543210"},
    )
    room = SimpleNamespace(name="bolo-call-123")
    ctx = SimpleNamespace(
        room=room,
        connect=AsyncMock(),
        wait_for_participant=AsyncMock(return_value=participant),
    )
    await phone_worker.serve_call(ctx)
    ctx.wait_for_participant.assert_awaited_once_with(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP
    )
    assert call.await_args.args[1:3] == (room, "sip-1")
    assert call.await_args.args[6] == "+919876543210"
    assert call.await_args.kwargs["phone_path"] is True
    llm.aclose.assert_awaited_once()
    tts.aclose.assert_awaited_once()

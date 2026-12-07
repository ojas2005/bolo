"""Provision the LiveKit half of an Indian inbound SIP trunk.

The carrier must first route a KYC-approved number to the project's LiveKit SIP URI.
This command only creates a trunk and an isolated per-call dispatch rule in LiveKit.
"""

import argparse
import asyncio
import ipaddress
import os
import re
from dataclasses import dataclass
from typing import Protocol

from livekit import api

AGENT_NAME = "bolo-phone"
ROOM_PREFIX = "bolo-call-"


@dataclass(frozen=True)
class SipPlan:
    provider: str
    number: str
    allowed_addresses: tuple[str, ...] = ()
    auth_username: str | None = None
    auth_password: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in {"plivo", "exotel"}:
            raise ValueError("provider must be plivo or exotel")
        if not re.fullmatch(r"\+91\d{10}", self.number):
            raise ValueError("number must be an Indian +91 E.164 number")
        for address in self.allowed_addresses:
            ipaddress.ip_network(address, strict=False)
        if bool(self.auth_username) != bool(self.auth_password):
            raise ValueError("SIP auth username and password must be set together")
        if not self.allowed_addresses and not self.auth_username:
            raise ValueError("restrict the inbound trunk by provider IP or SIP authentication")

    @property
    def trunk_name(self) -> str:
        return f"bolo-{self.provider}-{self.number}"

    @property
    def rule_name(self) -> str:
        return f"bolo-{self.provider}-isolated-{self.number}"


class SipService(Protocol):
    async def list_inbound_trunk(
        self, request: api.ListSIPInboundTrunkRequest
    ) -> api.ListSIPInboundTrunkResponse: ...

    async def create_inbound_trunk(
        self, request: api.CreateSIPInboundTrunkRequest
    ) -> api.SIPInboundTrunkInfo: ...

    async def list_dispatch_rule(
        self, request: api.ListSIPDispatchRuleRequest
    ) -> api.ListSIPDispatchRuleResponse: ...

    async def create_dispatch_rule(
        self, request: api.CreateSIPDispatchRuleRequest
    ) -> api.SIPDispatchRuleInfo: ...


async def ensure_route(sip: SipService, plan: SipPlan) -> tuple[str, str]:
    """Create or reuse our trunk and rule without changing other SIP resources."""
    found = await sip.list_inbound_trunk(api.ListSIPInboundTrunkRequest(numbers=[plan.number]))
    matches = [trunk for trunk in found.items if plan.number in trunk.numbers]
    if len(matches) > 1:
        raise RuntimeError(f"multiple inbound trunks match {plan.number}; resolve in LiveKit")
    if matches:
        trunk = matches[0]
        if (
            trunk.name != plan.trunk_name
            or set(trunk.numbers) != {plan.number}
            or set(trunk.allowed_addresses) != set(plan.allowed_addresses)
            or trunk.auth_username != (plan.auth_username or "")
        ):
            raise RuntimeError("an existing trunk uses this number with different settings")
    else:
        trunk = await sip.create_inbound_trunk(
            api.CreateSIPInboundTrunkRequest(
                trunk=api.SIPInboundTrunkInfo(
                    name=plan.trunk_name,
                    numbers=[plan.number],
                    allowed_addresses=list(plan.allowed_addresses),
                    auth_username=plan.auth_username or "",
                    auth_password=plan.auth_password or "",
                )
            )
        )

    found_rules = await sip.list_dispatch_rule(
        api.ListSIPDispatchRuleRequest(trunk_ids=[trunk.sip_trunk_id])
    )
    if found_rules.items:
        if len(found_rules.items) != 1:
            raise RuntimeError("multiple dispatch rules target this trunk; resolve in LiveKit")
        rule = found_rules.items[0]
        callee = rule.rule.dispatch_rule_callee
        if (
            rule.name != plan.rule_name
            or set(rule.trunk_ids) != {trunk.sip_trunk_id}
            or not rule.rule.HasField("dispatch_rule_callee")
            or callee.room_prefix != ROOM_PREFIX
            or not callee.randomize
            or [agent.agent_name for agent in rule.room_config.agents] != [AGENT_NAME]
            or rule.hide_phone_number
        ):
            raise RuntimeError("an existing dispatch rule targets this trunk differently")
    else:
        rule = await sip.create_dispatch_rule(
            api.CreateSIPDispatchRuleRequest(
                name=plan.rule_name,
                trunk_ids=[trunk.sip_trunk_id],
                rule=api.SIPDispatchRule(
                    dispatch_rule_callee=api.SIPDispatchRuleCallee(
                        room_prefix=ROOM_PREFIX, randomize=True
                    )
                ),
                room_config=api.RoomConfiguration(
                    agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)]
                ),
            )
        )
    return trunk.sip_trunk_id, rule.sip_dispatch_rule_id


async def provision(plan: SipPlan) -> tuple[str, str]:
    url = os.getenv("LIVEKIT_URL")
    key = os.getenv("LIVEKIT_API_KEY")
    secret = os.getenv("LIVEKIT_API_SECRET")
    if not (url and key and secret):
        raise ValueError("set LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET")
    client = api.LiveKitAPI(url=url, api_key=key, api_secret=secret)
    try:
        return await ensure_route(client.sip, plan)
    finally:
        await client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("plivo", "exotel"), required=True)
    parser.add_argument("--number", required=True, help="KYC-approved number, e.g. +911123456789")
    parser.add_argument("--allowed-address", action="append", default=[], help="carrier IP or CIDR")
    args = parser.parse_args()
    plan = SipPlan(
        provider=args.provider,
        number=args.number,
        allowed_addresses=tuple(args.allowed_address),
        auth_username=os.getenv("BOLO_SIP_AUTH_USERNAME"),
        auth_password=os.getenv("BOLO_SIP_AUTH_PASSWORD"),
    )
    trunk_id, rule_id = asyncio.run(provision(plan))
    print(f"Inbound trunk: {trunk_id}\nDispatch rule: {rule_id}")


if __name__ == "__main__":
    main()

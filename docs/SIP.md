# Indian phone entry point (BL-29)

The Bolo phone worker reuses the browser demo's streaming conversation in a separate
LiveKit room for each inbound call. LiveKit dispatches the named `bolo-phone` worker
into that room. The SIP caller's `sip.phoneNumber` is used for the customer and order;
the phone path applies WebRTC noise suppression before VAD and STT. A visible Indian
mobile caller ID is required by the current order API.

## Before provisioning

1. Obtain a KYC-approved Indian number and inbound SIP trunk from Plivo or Exotel.
   Configure the carrier to send the called number in `+91` E.164 format and the
   caller ID as an Indian mobile number. Keep carrier credentials out of Git.
2. Find the project's SIP subdomain in LiveKit Cloud. Configure the carrier's SIP
   destination as `<subdomain>.india.sip.livekit.cloud` to keep inbound SIP traffic
   in India. Host the worker and shop API in India too. The trunk creation API does
   not itself select the SIP region.
3. Set `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` for the LiveKit
   Agents worker and the setup command. Set `BOLO_GROQ_API_KEY`,
   `BOLO_SARVAM_API_KEY`, `BOLO_SHOP_API_TOKEN`, and `BOLO_SHOP_URL` for Bolo.
4. Secure the trunk with provider source IPs/CIDRs, or with SIP authentication if
   the carrier supports it. For auth, set `BOLO_SIP_AUTH_USERNAME` and
   `BOLO_SIP_AUTH_PASSWORD` in the local environment. LiveKit Cloud must enable
   `allowed_addresses` for IP restrictions to be enforced; verify that setting
   before relying on an IP-only trunk.

## Start and provision

Start the shop API and the worker before routing test traffic:

```sh
uv run uvicorn bolo.shop.app:app --host 0.0.0.0 --port 8000
uv run python -m bolo.phone_worker start
```

Create the LiveKit inbound trunk and dispatch rule after the provider has supplied
the approved number and source addresses (the example address is documentation-only):

```sh
uv run python -m bolo.sip_setup --provider plivo \
  --number +911123456789 --allowed-address 192.0.2.0/24
```

The command can be rerun with the same settings. It reuses matching Bolo resources
and refuses to modify a trunk or dispatch rule owned by another configuration. It
does not configure Plivo/Exotel, purchase a number, or verify KYC. If the provider
requires authentication instead of an IP allowlist, omit `--allowed-address` and set
the two `BOLO_SIP_AUTH_*` variables. Do not pass a password on the command line.

The dispatch rule scopes to the new trunk and uses a randomized callee room name,
so concurrent callers are isolated. The room name contains the **called business
number**, never the caller number. It dispatches `bolo-phone` automatically.

## Live verification

Call the approved number from an Indian mobile and confirm that:

- the call reaches the `bolo-phone` worker, plays the consent notice, and completes
  an order with the real caller number;
- the LiveKit SIP participant has the expected `sip.trunkID`, `sip.ruleID`,
  `sip.trunkPhoneNumber`, and `sip.phoneNumber` attributes;
- two simultaneous calls enter different rooms and cannot hear each other;
- the LiveKit SIP details show the India region, and BL-30 phone-path latency and
  product accuracy are measured on recordings from this real trunk.

BL-29 remains **To do** until that live call succeeds. BL-30's current results use a
simulated 8 kHz trunk and cannot establish the live phone acceptance target.

LiveKit references: [inbound trunks](https://docs.livekit.io/telephony/accepting-calls/inbound-trunk/),
[dispatch rules](https://docs.livekit.io/telephony/accepting-calls/dispatch-rule/),
[SIP caller attributes](https://docs.livekit.io/reference/telephony/sip-participant/),
[India SIP region pinning](https://docs.livekit.io/telephony/features/region-pinning/),
and [telephony testing](https://docs.livekit.io/telephony/testing/).

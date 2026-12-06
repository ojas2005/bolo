# Local LiveKit

From the repository root, with Docker Desktop running:

```sh
docker compose -f infra/livekit/docker-compose.yml up -d
export BOLO_LIVEKIT_URL=ws://localhost:7880
export BOLO_LIVEKIT_API_KEY=devkey
export BOLO_LIVEKIT_API_SECRET=secret
uv run python -m bolo.pipeline.livekit_echo --room test
```

The official `livekit/livekit-server:v1.13.11` image runs in `--dev` mode,
which supplies `devkey` / `secret`. Host ports bind only to loopback: 7880/TCP
for signalling, 7881/TCP for media fallback, and 7882/UDP for media. The advertised
node address is loopback too, including on Docker Desktop. This setup is for
browsers and Python participants on the same machine, not other LAN devices.
These local values are also in `.env.example`; application defaults contain no
LiveKit URL or credentials.

In another terminal with the same environment, start the shop with its usual
database and `BOLO_SHOP_API_TOKEN` configured:

```sh
uv run uvicorn bolo.shop.app:app --host 127.0.0.1 --port 8000
```

Sign in at <http://localhost:8000/dashboard/>, then open
<http://localhost:8000/dashboard/call.html>. Join `test`, allow the microphone,
and use headphones. The local meter should move; the echo participant sends
your voice back. If playback is blocked, press **Enable audio**. **Leave** stops
the microphone and disconnects. The page uses the dashboard session cookie.
Use localhost (or HTTPS outside this local setup) for browser microphone access.
Run only one echo participant per room to avoid echo loops between bots.

The browser SDK is the official `livekit-client` **2.26.2** UMD distribution,
vendored in `src/bolo/shop/dashboard/vendor/` with its Apache-2.0 licence.
Source: <https://registry.npmjs.org/livekit-client/-/livekit-client-2.26.2.tgz>.
The page loads scripts locally and contacts only the shop and configured LiveKit
server; it uses no CDN, model API, or external service.

Run the real audio test (prints measured round trip, including a 50 ms analysis
window; skips with a reason if the configured server cannot be reached):

```sh
uv run pytest -q -s tests/test_livekit_echo.py
```

Stop the echo and shop processes with Ctrl-C, then stop LiveKit:

```sh
docker compose -f infra/livekit/docker-compose.yml down
```

## Production region

Production runs in an **India region**: LiveKit Cloud India, or self-hosted in
an Indian data centre such as AWS `ap-south-1`. Bolo's TRAI deployment requirement
is that Indian numbers terminate SIP and media in India; configure both SIP
termination and media routing accordingly. The local dev server is not a
production deployment. Use production credentials, TLS, and an India-region
deployment instead of these public development credentials.

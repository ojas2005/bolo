/* livekit-client 2.26.2 is vendored locally; see vendor/livekit-client-LICENSE. */
const { Room, RoomEvent, Track } = LivekitClient;
const $ = (id) => document.getElementById(id);
let room = null;
let audioContext = null;
let meterFrame = 0;

function state(value) {
  $('state').textContent = value;
  $('state').dataset.attention = String(value === 'Reconnecting');
}

function notice(message) {
  $('status').textContent = message;
  $('status').hidden = !message;
}

function remoteState() {
  const count = $('remote-audio').childElementCount;
  $('remote-state').textContent = count ? `${count} remote audio track${count === 1 ? '' : 's'}` : 'No remote audio';
}

function meter(track) {
  audioContext = new AudioContext();
  const input = audioContext.createMediaStreamSource(new MediaStream([track.mediaStreamTrack]));
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 1024;
  input.connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  void audioContext.resume();
  function update() {
    analyser.getFloatTimeDomainData(samples);
    const rms = Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length);
    const level = Math.min(100, Math.round(rms * 400));
    $('mic-level').setAttribute('aria-valuenow', String(level));
    $('mic-fill').style.transform = `scaleX(${level / 100})`;
    meterFrame = requestAnimationFrame(update);
  }
  update();
}

async function leave() {
  const previous = room;
  room = null;
  cancelAnimationFrame(meterFrame);
  const context = audioContext;
  audioContext = null;
  $('mic-level').setAttribute('aria-valuenow', '0');
  $('mic-fill').style.transform = 'scaleX(0)';
  $('remote-audio').replaceChildren();
  $('enable-audio').hidden = true;
  remoteState();
  state('Disconnected');
  $('join').textContent = 'Join';
  $('room').disabled = false;
  if (context) await context.close();
  if (previous) await previous.disconnect();
}

$('call-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('join').disabled = true;
  notice('');
  try {
    if (room) {
      await leave();
      return;
    }
    state('Connecting');
    $('room').disabled = true;
    const response = await fetch('/livekit/token', {
      method: 'POST', credentials: 'same-origin', cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room: $('room').value }),
    });
    if (response.status === 401) throw new Error('Sign in on the Orders page, then return here.');
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Check the room name and try again.');
    const current = new Room();
    room = current;
    current.on(RoomEvent.ConnectionStateChanged, (value) => {
      if (room === current) state(value.charAt(0).toUpperCase() + value.slice(1));
    });
    current.on(RoomEvent.TrackSubscribed, (track) => {
      if (room !== current || track.kind !== Track.Kind.Audio) return;
      const audio = track.attach();
      $('remote-audio').append(audio);
      remoteState();
      void audio.play().catch(() => { $('enable-audio').hidden = false; });
    });
    current.on(RoomEvent.TrackUnsubscribed, (track) => {
      track.detach().forEach((element) => element.remove());
      remoteState();
    });
    current.on(RoomEvent.AudioPlaybackStatusChanged, () => {
      if (room === current) $('enable-audio').hidden = current.canPlaybackAudio;
    });
    current.on(RoomEvent.Disconnected, () => {
      if (room === current) void leave();
    });
    await current.connect(data.url, data.token);
    await current.startAudio();
    const publication = await current.localParticipant.setMicrophoneEnabled(true);
    if (room !== current) return;
    if (publication?.track) meter(publication.track);
    $('join').textContent = 'Leave';
  } catch (error) {
    await leave();
    notice(error instanceof Error ? error.message : 'Could not join the call. Try again.');
  } finally {
    $('join').disabled = false;
  }
});

$('enable-audio').addEventListener('click', async () => {
  try {
    await room?.startAudio();
    await audioContext?.resume();
    await Promise.all(Array.from($('remote-audio').children, (audio) => audio.play()));
    $('enable-audio').hidden = true;
  } catch {
    notice('Audio is blocked. Allow sound for this page and try again.');
  }
});
window.addEventListener('pagehide', () => { void leave(); });

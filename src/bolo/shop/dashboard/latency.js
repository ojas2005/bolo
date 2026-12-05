const $ = (id) => document.getElementById(id);
const LABELS = {
  end_of_turn: 'End of turn',
  final_transcript: 'Final transcript',
  llm_first_token: 'LLM first token',
  llm_first_phrase: 'LLM first phrase',
  tts_first_audio: 'TTS first audio',
  playout: 'Playout',
  voice_to_voice: 'Voice to voice',
};
const ms = (value) => (value === null ? '–' : `${Math.round(value)}`);

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function status(message, link) {
  $('status').replaceChildren(message);
  if (link) $('status').append(' ', link);
  $('status').hidden = false;
}

function row(span) {
  const over = span.budget_ms !== null && span.p50 !== null && span.p50 > span.budget_ms;
  const tr = node('tr', span.span === 'voice_to_voice' ? 'total-row' : '');
  if (over) tr.classList.add('over');
  const name = node('th', '', LABELS[span.span] ?? span.span);
  name.scope = 'row';
  const bar = node('td', 'bar-col');
  if (span.budget_ms !== null && span.p50 !== null) {
    const track = node('span', 'bar');
    const fill = node('span', 'bar-fill');
    fill.style.transform = `scaleX(${Math.min(span.p50 / span.budget_ms, 1)})`;
    track.append(fill);
    track.title = `${Math.round((100 * span.p50) / span.budget_ms)}% of budget`;
    bar.append(track);
  }
  tr.append(name, node('td', 'num', ms(span.p50)), node('td', 'num muted', ms(span.p90)),
    node('td', 'num muted', span.budget_ms === null ? '–' : String(span.budget_ms)), bar);
  return tr;
}

async function load() {
  let response;
  try {
    response = await fetch('/latency', { credentials: 'same-origin', cache: 'no-store' });
  } catch {
    status('Could not reach the server. Retrying…');
    return;
  }
  if (response.status === 401) {
    const link = node('a', '', 'Sign in on the orders page');
    link.href = './';
    status('You are signed out.', link);
    $('report').hidden = true;
    return;
  }
  if (!response.ok) {
    status('Could not load latency. Retrying…');
    return;
  }
  const summary = await response.json();
  $('status').hidden = true;
  $('report').hidden = false;
  const v2v = summary.spans.find((s) => s.span === 'voice_to_voice');
  $('hero-p50').textContent = ms(v2v?.p50 ?? null);
  document.querySelector('.hero').classList.toggle('over', Boolean(v2v?.p50 > v2v?.budget_ms));
  $('hero-meta').textContent = summary.traces
    ? `p90 ${ms(v2v?.p90 ?? null)} ms · budget ${v2v?.budget_ms} ms · last ${summary.traces} turns`
      + (summary.interrupted ? `, ${summary.interrupted} interrupted` : '')
    : 'No turns traced yet. Traces appear once calls run through the pipeline.';
  $('span-rows').replaceChildren(...summary.spans.map(row));
}

void load();
setInterval(load, 10000);

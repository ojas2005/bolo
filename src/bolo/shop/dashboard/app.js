const $ = (id) => document.getElementById(id);
const orders = new Map();
const messages = new Map();
const pendingMessages = new Set();
const seen = new Set();
const pending = new Map();
const highlights = new Map();
const rank = { confirmed: 0, packed: 1, delivered: 2, cancelled: 2 };
let session = new AbortController();
let stream;
let loadTask;
let reloadQueued = false;
let retryTimer;
let streamTimer;
let hydrated = false;
let soundEnabled = false;
let audioContext;

const indiaDay = new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Kolkata' });
const indiaTime = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata', hour: 'numeric', minute: '2-digit', hour12: true,
});
const indiaDate = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata', day: 'numeric', month: 'short', year: 'numeric',
});
const rupees = (paise) => new Intl.NumberFormat('en-IN', {
  style: 'currency', currency: 'INR',
  minimumFractionDigits: paise % 100 === 0 ? 0 : 2,
  maximumFractionDigits: 2,
}).format(paise / 100);

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

async function request(url, options = {}) {
  const response = await fetch(url, {
    ...options, credentials: 'same-origin', signal: session.signal,
    cache: 'no-store',
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(typeof body.detail === 'string' ? body.detail : 'Please try again.');
    error.status = response.status;
    throw error;
  }
  return response.status === 204 ? null : response.json();
}

function jsonRequest(method, body) {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
}

function setConnection(live) {
  $('connection').textContent = live ? 'Live' : 'Reconnecting…';
  $('connection').classList.toggle('live', live);
}

function showLogin(message = '') {
  session.abort();
  session = new AbortController();
  stream?.close();
  stream = undefined;
  clearTimeout(retryTimer);
  clearTimeout(streamTimer);
  loadTask = undefined;
  reloadQueued = false;
  hydrated = false;
  orders.clear();
  messages.clear();
  pendingMessages.clear();
  $('message-list').replaceChildren();
  $('messages').hidden = true;
  seen.clear();
  pending.clear();
  for (const timer of highlights.values()) clearTimeout(timer);
  highlights.clear();
  for (const lane of ['new', 'packed', 'done']) $(`${lane}-orders`).replaceChildren();
  $('dashboard').hidden = true;
  $('shop-controls').hidden = true;
  $('loading').hidden = true;
  $('sync-error').hidden = true;
  $('action-error').hidden = true;
  $('announcements').textContent = '';
  $('login').hidden = false;
  $('login-error').textContent = message;
  $('token').value = '';
  $('token').removeAttribute('aria-invalid');
  $('token').focus();
  soundEnabled = false;
  updateSound();
}

function authExpired(error) {
  if (error.status !== 401) return false;
  showLogin(hydrated ? 'Your session has ended. Sign in again.' : '');
  return true;
}

function showActionError(message) {
  $('action-error').textContent = message;
  $('action-error').hidden = !message;
}

// Status transitions only move forward. A slow PATCH response or GET snapshot
// must not replace a newer SSE update (there is no server revision field).
function newer(previous, incoming) {
  return previous && rank[previous.status] > rank[incoming.status] ? previous : incoming;
}

function announce(incoming) {
  const fresh = incoming.filter((order) => !seen.has(order.id) && order.status === 'confirmed');
  for (const order of incoming) seen.add(order.id);
  if (!fresh.length || !hydrated) return;
  for (const order of fresh) {
    highlights.set(order.id, setTimeout(() => {
      highlights.delete(order.id);
      document.getElementById(`order-${order.id}`)?.classList.remove('new-arrival');
    }, 6000));
  }
  $('announcements').textContent = fresh.length === 1
    ? `New order #${fresh[0].id}, ${rupees(fresh[0].total_paise)}.`
    : `${fresh.length} new orders received.`;
  beep();
}

function merge(order) {
  announce([order]);
  orders.set(order.id, newer(orders.get(order.id), order));
  trimOrders();
  render();
}

function trimOrders() {
  const sorted = [...orders.keys()].sort((a, b) => b - a);
  for (const id of sorted.slice(100)) orders.delete(id);
}

function reloadOrders() {
  if (loadTask) {
    reloadQueued = true;
    return loadTask;
  }
  const currentSession = session;
  // Keep updates received while this snapshot is in flight, including new ids.
  const before = new Map(orders);
  const beforeMessages = new Map(messages);
  $('retry').disabled = true;
  loadTask = (async () => {
    try {
      const [snapshot, messageSnapshot] = await Promise.all([
        request('/orders'), request('/messages?handled=false'),
      ]);
      if (currentSession !== session) return;
      const nextMessages = new Map(messageSnapshot.map((message) => [
        message.id, messages.get(message.id)?.handled ? messages.get(message.id) : message,
      ]));
      for (const [id, message] of messages) {
        if (beforeMessages.get(id) !== message) nextMessages.set(id, message);
      }
      messages.clear();
      for (const [id, message] of nextMessages) messages.set(id, message);
      renderMessages();
      announce(snapshot);
      const next = new Map(snapshot.map((order) => [order.id, newer(orders.get(order.id), order)]));
      for (const [id, order] of orders) {
        if (before.get(id) !== order) next.set(id, newer(next.get(id), order));
      }
      orders.clear();
      for (const [id, order] of next) orders.set(id, order);
      trimOrders();
      const firstLoad = !hydrated;
      hydrated = true;
      $('loading').hidden = true;
      $('login').hidden = true;
      $('dashboard').hidden = false;
      $('shop-controls').hidden = false;
      $('sync-error').hidden = true;
      clearTimeout(retryTimer);
      render();
      if (firstLoad) $('new-title').focus({ preventScroll: true });
      if (!stream) connect();
    } catch (error) {
      if (currentSession !== session || error.name === 'AbortError' || authExpired(error)) return;
      $('loading').hidden = true;
      $('sync-message').textContent = hydrated
        ? 'Could not refresh orders. The board may be out of date. Retrying…'
        : 'Could not load orders. Check your connection and try again.';
      $('sync-error').hidden = false;
      clearTimeout(retryTimer);
      retryTimer = setTimeout(reloadOrders, 5000);
    } finally {
      if (currentSession === session) {
        loadTask = undefined;
        $('retry').disabled = false;
        if (reloadQueued) {
          reloadQueued = false;
          void reloadOrders();
        }
      }
    }
  })();
  return loadTask;
}

function connect() {
  clearTimeout(streamTimer);
  const source = new EventSource('/orders/events');
  stream = source;
  setConnection(false);
  source.addEventListener('open', () => {
    if (stream !== source) return;
    setConnection(true);
    // SSE has no replay: refresh on the first connection AND every reconnect.
    void reloadOrders();
  });
  source.addEventListener('order', (event) => {
    if (stream !== source) return;
    try {
      const order = JSON.parse(event.data);
      if (!Number.isSafeInteger(order.id) || !Object.hasOwn(rank, order.status) || !Array.isArray(order.items)) {
        throw new Error('Invalid order event');
      }
      merge(order);
    } catch {
      void reloadOrders();
    }
  });
  source.addEventListener('message', (event) => {
    if (stream !== source) return;
    try {
      const message = JSON.parse(event.data);
      if (!Number.isSafeInteger(message.id) || typeof message.handled !== 'boolean') {
        throw new Error('Invalid message event');
      }
      mergeMessage(message);
    } catch {
      void reloadOrders();
    }
  });
  source.addEventListener('error', () => {
    if (stream !== source) return;
    setConnection(false);
    // EventSource hides HTTP status; GET detects expired cookies and shows login.
    void reloadOrders();
    if (source.readyState === EventSource.CLOSED) {
      streamTimer = setTimeout(() => {
        if (stream === source) connect();
      }, 3000);
    }
  });
}

function mergeMessage(message) {
  // Handling is final: a late create event must not resurrect a completed message.
  if (!messages.get(message.id)?.handled) messages.set(message.id, message);
  renderMessages();
}

function renderMessages() {
  const hadFocus = $('messages').contains(document.activeElement);
  const focusKey = document.activeElement?.dataset.messageFocus;
  const list = [...messages.values()].filter((message) => !message.handled)
    .sort((a, b) => a.id - b.id);
  $('messages').hidden = list.length === 0;
  $('messages-count').textContent = list.length;
  $('message-list').replaceChildren(...list.map((message) => {
    const article = node('article', 'message');
    const details = node('div', 'message-details');
    const phone = node('a', 'phone', String(message.phone).replace(/^\+91(\d{5})(\d{5})$/, '+91 $1 $2'));
    phone.href = `tel:${String(message.phone).replace(/[^+\d]/g, '')}`;
    phone.dataset.messageFocus = `${message.id}-phone`;
    const placed = new Date(message.created_at);
    const time = node('time', 'meta', `${indiaDate.format(placed)}, ${indiaTime.format(placed).toLowerCase()}`);
    time.dateTime = message.created_at;
    details.append(phone, time, node('p', 'message-text', message.text));
    const button = node('button', 'primary', pendingMessages.has(message.id) ? 'Saving…' : 'Done');
    button.type = 'button';
    button.disabled = pendingMessages.has(message.id);
    button.dataset.messageFocus = `${message.id}-done`;
    button.setAttribute('aria-label', `Done with message from ${message.phone}`);
    button.addEventListener('click', () => handleMessage(message.id));
    article.append(details, button);
    return article;
  }));
  if (hadFocus) {
    const target = [...document.querySelectorAll('[data-message-focus]')]
      .find((element) => element.dataset.messageFocus === focusKey && !element.disabled);
    (target || (list.length ? $('messages-title') : $('new-title'))).focus({ preventScroll: true });
  }
}

async function handleMessage(id) {
  if (pendingMessages.has(id)) return;
  const currentSession = session;
  pendingMessages.add(id);
  showActionError('');
  renderMessages();
  try {
    const message = await request(`/messages/${id}`, jsonRequest('PATCH', { handled: true }));
    if (currentSession !== session) return;
    mergeMessage(message);
  } catch (error) {
    if (currentSession !== session || error.name === 'AbortError' || authExpired(error)) return;
    showActionError(`Could not mark message done. ${error.message}`);
  } finally {
    if (currentSession === session) {
      pendingMessages.delete(id);
      renderMessages();
    }
  }
}

const LATE_MINUTES = 15; // a New order waiting this long turns haldi

function waited(placed) {
  const minutes = Math.floor((Date.now() - placed) / 60000);
  if (minutes < 1) return { text: 'just now', minutes };
  if (minutes < 60) return { text: `${minutes} min`, minutes };
  return { text: `${Math.floor(minutes / 60)} h ${minutes % 60} min`, minutes };
}

function card(order) {
  const article = node('article', `order ${order.status}`);
  article.id = `order-${order.id}`;
  article.setAttribute('aria-labelledby', `order-title-${order.id}`);
  if (highlights.has(order.id)) article.classList.add('new-arrival');
  const top = node('div', 'order-top');
  const title = node('h3', '', `#${order.id}`);
  title.id = `order-title-${order.id}`;
  title.tabIndex = -1;
  const placed = new Date(order.created_at);
  const today = indiaDay.format(placed) === indiaDay.format(new Date());
  let when = today ? indiaTime.format(placed).toLowerCase() : indiaDate.format(placed);
  const open = order.status === 'confirmed' || order.status === 'packed';
  const wait = waited(placed);
  if (open && today) when += ` · ${wait.text}`;
  const time = node('time', '', when);
  time.dateTime = order.created_at;
  time.title = `${indiaDate.format(placed)}, ${indiaTime.format(placed)} IST`;
  if (order.status === 'confirmed' && wait.minutes >= LATE_MINUTES) time.classList.add('late');
  top.append(title, time);
  // "+919876543210" -> "+91 98765 43210", easier to read out or dial; other formats pass through.
  const phone = node('a', 'phone', String(order.phone).replace(/^\+91(\d{5})(\d{5})$/, '+91 $1 $2'));
  phone.href = `tel:${String(order.phone).replace(/[^+\d]/g, '')}`;
  phone.dataset.focus = `${order.id}-phone`;
  const meta = node('p', 'meta', [
    order.fulfilment === 'delivery' ? 'Delivery' : 'Pickup',
    order.payment === 'upi' ? 'UPI' : 'Cash',
  ].join(' · '));
  if (!open) {
    meta.append(' · ', node('span', 'state', order.status === 'cancelled' ? 'Cancelled' : 'Delivered'));
  }
  const items = node('ul', 'items');
  for (const item of order.items) {
    const line = node('li');
    const name = node('span', 'name', `${item.name} `);
    name.append(node('span', 'size', item.size));
    line.append(node('span', 'qty', `${item.qty}×`), name,
      node('span', 'amount', rupees(item.price_paise * item.qty)));
    items.append(line);
  }
  const total = node('div', 'order-total');
  total.append(node('span', '', 'Total'), node('strong', '', rupees(order.total_paise)));
  article.append(top, phone, meta, items, total);
  if (order.status === 'confirmed' || order.status === 'packed') {
    const actions = node('div', 'actions');
    const next = order.status === 'confirmed' ? 'packed' : 'delivered';
    for (const status of [next, 'cancelled']) {
      const label = status === 'cancelled' ? 'Cancel' : `Mark ${status}`;
      const button = node('button', status === 'cancelled' ? 'cancel' : 'primary',
        pending.get(order.id) === status ? 'Saving…' : label);
      button.type = 'button';
      button.disabled = pending.has(order.id);
      button.dataset.focus = `${order.id}-${status}`;
      button.setAttribute('aria-label', `${label} order #${order.id}`);
      button.addEventListener('click', () => changeStatus(order, status));
      actions.append(button);
    }
    article.append(actions);
  }
  return article;
}

// Presentation only: snapshot the visible geometry before the existing render.
// Keep arrival timestamps on the DOM so ordinary updates do not restart the glow.
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const motionTiming = { duration: 300, easing: 'cubic-bezier(.23,1,.32,1)' };
const ARRIVAL_MS = 6000; // matches the settle animation in style.css

function captureBoardMotion() {
  const cards = new Map([...document.querySelectorAll('.order')].map((element) => [
    element.id, {
      rect: element.getBoundingClientRect(),
      opacity: getComputedStyle(element).opacity,
      arrivedAt: element.dataset.arrivedAt,
    },
  ]));
  const counts = new Map([...document.querySelectorAll('.count')]
    .map((element) => [element.id, element.textContent]));
  return { cards, counts };
}

function animateBoard({ cards, counts }) {
  const now = performance.now();
  // Read every final position before writing transforms (FLIP).
  const positions = [...document.querySelectorAll('.order')].map((element) => ({
    element, rect: element.getBoundingClientRect(), before: cards.get(element.id),
  }));
  for (const { element, rect, before } of positions) {
    if (element.classList.contains('new-arrival')) {
      const arrivedAt = before?.arrivedAt || String(now);
      element.dataset.arrivedAt = arrivedAt;
      element.style.setProperty('--arrival-delay', `${-Math.min(now - Number(arrivedAt), ARRIVAL_MS)}ms`);
    }
    if (reducedMotion.matches) continue;
    if (before) {
      const x = before.rect.left - rect.left;
      const y = before.rect.top - rect.top;
      if (Math.abs(x) > .5 || Math.abs(y) > .5 || Number(before.opacity) < 1) {
        element.style.zIndex = '2';
        const animation = element.animate([
          { transform: `translate(${x}px, ${y}px)`, opacity: before.opacity },
          { transform: 'translate(0, 0)', opacity: 1 },
        ], motionTiming);
        const finish = () => element.style.removeProperty('z-index');
        animation.addEventListener('finish', finish, { once: true });
        animation.addEventListener('cancel', finish, { once: true });
      }
    } else if (element.classList.contains('new-arrival')) {
      element.animate([
        { transform: 'translateY(8px)', opacity: 0 },
        { transform: 'translateY(0)', opacity: 1 },
      ], motionTiming);
    }
  }
  if (!reducedMotion.matches) {
    for (const element of document.querySelectorAll('.count')) {
      if (counts.get(element.id) !== element.textContent) {
        element.getAnimations().forEach((animation) => animation.cancel());
        element.animate([
          { transform: 'translateY(6px)', opacity: .4 },
          { transform: 'translateY(0)', opacity: 1 },
        ], { ...motionTiming, duration: 220 });
      }
    }
  }
}

reducedMotion.addEventListener('change', () => {
  if (reducedMotion.matches) {
    document.querySelectorAll('.order, .count').forEach((element) => {
      element.getAnimations().forEach((animation) => animation.cancel());
    });
  }
});

function render() {
  const motion = captureBoardMotion();
  const focused = document.activeElement;
  const focusKey = focused?.dataset.focus;
  const focusOrder = focused?.closest('.order')?.id;
  const sorted = [...orders.values()].sort((a, b) => b.id - a.id);
  // New and Packed are queues: the order waiting longest goes first. Done is history: newest first.
  const queue = (status) => sorted.filter((o) => o.status === status).reverse();
  const lanes = [
    ['new', queue('confirmed'), 'No new orders', 'Incoming orders will appear here.'],
    ['packed', queue('packed'), 'Nothing waiting', 'Packed orders are ready to hand over.'],
    ['done', sorted.filter((o) => ['delivered', 'cancelled'].includes(o.status)).slice(0, 20), 'No completed orders', 'Delivered and cancelled orders appear here.'],
  ];
  for (const [lane, list, heading, description] of lanes) {
    $(`${lane}-count`).textContent = list.length;
    $(`${lane}-count`).classList.toggle('has', list.length > 0);
    const content = list.map(card);
    if (!content.length) {
      const empty = node('p', 'empty');
      empty.append(node('strong', '', heading), document.createTextNode(description));
      content.push(empty);
    }
    $(`${lane}-orders`).replaceChildren(...content);
  }
  // Refreshes must not strand a keyboard user when a card moves or is rebuilt.
  if (focusOrder) {
    const target = [...document.querySelectorAll('[data-focus]')]
      .find((element) => element.dataset.focus === focusKey && !element.disabled);
    (target || $(focusOrder)?.querySelector('h3') || $('new-title')).focus({ preventScroll: true });
  }
  animateBoard(motion);
}

async function changeStatus(order, status) {
  if (pending.has(order.id)) return;
  if (status === 'cancelled' && !window.confirm(`Cancel order #${order.id}? This cannot be undone.`)) return;
  const currentSession = session;
  pending.set(order.id, status);
  showActionError('');
  render();
  try {
    const updated = await request(`/orders/${encodeURIComponent(order.id)}`, jsonRequest('PATCH', { status }));
    if (currentSession === session) merge(updated);
  } catch (error) {
    if (currentSession !== session || error.name === 'AbortError' || authExpired(error)) return;
    showActionError(error.status === 409 ? error.message : `Could not update order #${order.id}. ${error.message}`);
    // A failed connection can hide a successful write; reload before retrying.
    await reloadOrders();
  } finally {
    if (currentSession === session) {
      pending.delete(order.id);
      render();
    }
  }
}

function updateSound() {
  $('sound').textContent = soundEnabled ? 'Sound on' : 'Sound off';
  $('sound').setAttribute('aria-pressed', String(soundEnabled));
}

function beep() {
  if (!soundEnabled || audioContext?.state !== 'running') return;
  const tone = audioContext.createOscillator();
  const volume = audioContext.createGain();
  tone.connect(volume);
  volume.connect(audioContext.destination);
  tone.frequency.value = 740;
  const now = audioContext.currentTime;
  volume.gain.setValueAtTime(0, now);
  volume.gain.linearRampToValueAtTime(0.12, now + 0.02);
  volume.gain.exponentialRampToValueAtTime(0.001, now + 0.25);
  tone.start(now);
  tone.stop(now + 0.26);
  tone.onended = () => { tone.disconnect(); volume.disconnect(); };
}

$('sound').addEventListener('click', async () => {
  const currentSession = session;
  $('sound').disabled = true;
  try {
    if (!soundEnabled) {
      const Audio = window.AudioContext || window.webkitAudioContext;
      if (!Audio) throw new Error('Audio unavailable');
      audioContext ||= new Audio();
      await audioContext.resume();
    }
    if (currentSession === session) {
      soundEnabled = !soundEnabled;
      updateSound();
      beep();
    }
  } catch {
    showActionError('Sound is unavailable in this browser. New orders will still be highlighted.');
  } finally {
    $('sound').disabled = false;
  }
});

$('login-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('login-submit').disabled = true;
  $('login-submit').textContent = 'Signing in…';
  $('login-error').textContent = '';
  $('token').removeAttribute('aria-invalid');
  try {
    await request('/auth/login', jsonRequest('POST', { token: $('token').value }));
    $('token').value = '';
    await reloadOrders();
  } catch (error) {
    $('login-error').textContent = error.status === 401
      ? 'That shop token is incorrect. Try again.' : 'Could not sign in. Check your connection and try again.';
    if (error.status === 401) $('token').setAttribute('aria-invalid', 'true');
    $('token').focus();
  } finally {
    $('login-submit').disabled = false;
    $('login-submit').textContent = 'Sign in';
  }
});

$('logout').addEventListener('click', async () => {
  $('logout').disabled = true;
  try {
    await request('/auth/logout', { method: 'POST' });
    showLogin();
  } catch (error) {
    if (!authExpired(error)) showActionError('Could not sign out. Check your connection and try again.');
  } finally {
    $('logout').disabled = false;
  }
});
$('retry').addEventListener('click', () => { void reloadOrders(); });
// Refresh relative dates when a counter stays open across midnight in India.
setInterval(() => { if (hydrated) render(); }, 60000);
void reloadOrders();

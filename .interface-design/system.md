# Bolo interface system

Source of truth for Bolo's product UI (today: the shopkeeper dashboard in `src/bolo/shop/dashboard/`). Values below are what ships in `style.css`; change both together.

## Direction

- **Who:** a kirana shopkeeper at the counter, glancing at a phone or tablet between customers.
- **Job:** see new phone orders, pack them, hand them over. Nothing else competes.
- **Feel:** the clarity of a printed bill. Monochrome ink on paper, like modern AI-platform product UI, with colour only when it carries meaning.
- **Signature:** the order card is a *parchi* (bill slip): mono quantity column, line amounts right-aligned, dashed rules between sections, the total as the largest number.

### Never

Gradient accents (especially purple to blue), glass or blurred cards, animated mesh backgrounds, dot grids, decorative waveforms, eyebrow labels above headings, coloured bullet dots before titles, pill badges for plain facts. These read as generic AI output; they were removed in PR #13.

## Colour

One hue family (neutral), lightness shifts only. One accent.

| Token | Role | Dark | Light |
|---|---|---|---|
| `--counter` | page | `#0b0b0c` | `#f7f7f6` |
| `--tray` | lane background (over counter) | `rgb(255 255 255 / .022)` | `rgb(0 0 0 / .028)` |
| `--slip` | card | `#141416` | `#ffffff` |
| `--slip-hover` | hover fill | `#1b1b1e` | `#fafafa` |
| `--well` | inputs (inset, a step darker) | `#0e0e10` | `#f1f1f0` |
| `--ink` | primary text, primary button fill | `#ededee` | `#161618` |
| `--ink-2` | secondary text, amounts | `#b6b6bb` | `#48484d` |
| `--ink-3` | meta, labels, counts | `#8b8b92` | `#6a6a70` |
| `--ink-4` | disabled, separators only (not body text) | `#56565c` | `#a6a6ab` |
| `--rule` | hairline | `rgb(255 255 255 / .08)` | `rgb(0 0 0 / .08)` |
| `--rule-strong` | dashed slip rules, input outline | `rgb(255 255 255 / .15)` | `rgb(0 0 0 / .16)` |
| `--haldi` | **the accent** | `#f0a63a` | `#9a4f00` |
| `--haldi-wash` / `--haldi-edge` | arrival glow fill / ring | `.10` / `.55` alpha | `.14` / `.45` alpha |
| `--sindoor` | errors, cancelled, destructive hover | `#f27a7d` | `#be3a30` |

**Haldi means "needs the shopkeeper", nothing else:** a new arrival (glow), the New lane count when > 0, a New order waiting ≥ 15 min (its time turns haldi), the connection while reconnecting. Delivered is plain ink, not green.

**Contrast:** every text token is ≥ 5.18:1 on every surface it sits on, in both themes (`ink-3` light is the floor). Re-measure when touching a colour.

## Type

- Sans: `Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui`. Mono: `ui-monospace, "SF Mono", Menlo, Consolas`. No webfonts or external requests.
- Base 15px / 1.5. Scale: 13 meta · 14 controls, items, lane titles · 15 body · 17 phone, wordmark · 18 done total · 22 open-order total · 24 sign-in heading.
- Hierarchy by weight and ink before size: total 22/650/ink, phone 17/600/ink, item 14/400/ink, meta 13/400–500/ink-3.
- Mono for order numbers (`#1042`) and quantities (`4×`). `tabular-nums` on every changing number (totals, amounts, counts, times, phones).
- Headings tighten: `-.01em` to `-.025em`.

## Space, depth, radius

- 4px base. Density: lane gap 16 (10 below 1000px), lane padding 6, card gap 6, card padding `14px 16px 16px`, slip sections 12, header 60px tall with 24px sides (16 on small screens).
- Depth is **borders only**: `--lift` is a 1px ring on dark; light adds two faint shadows. No drop shadows elsewhere.
- Radius scale: 6 focus ring · 8 buttons and inputs · 10 cards and notices · 16 lanes. Concentric: lane 16 = card 10 + lane padding 6.

## Components

- **Primary button:** 44px tall, 0 16px, radius 8, 14/600, fill `--ink`, text `--counter`; hover fill `--ink-2`. One per card, the forward action ("Mark packed", "Mark delivered").
- **Quiet button** (header): 36px visible with a 44px hit area via `::after`, 13/500, `--ink-2`, no border; `aria-pressed=true` gets the tray fill.
- **Cancel:** text button, `--ink-3`, turns `--sindoor` on hover; always behind `confirm()`.
- **Order card:** `#id` mono 13 ink-3 and placed time right · phone link 44px tall · meta "Delivery · Cash" 13 ink-3 (status appended in Done; "Cancelled" in sindoor) · dashed rule · items grid `3ch | 1fr | auto` (qty, name + size in ink-3, amount) · dashed rule · Total row · actions.
- **Lanes:** tray with an inset hairline; title 14/600 with a plain count (no pill). New and Packed are queues (oldest first); Done is history (newest first, last 20, quieter ink).
- **Inputs:** 44px, radius 8, `--well` fill, inset 1px `--rule-strong`; focus inset `--ink-3` plus a 3px `--rule` halo; invalid inset `--sindoor`.
- **Empty lane:** centred 13 ink-3 with a 14/500 ink-2 line above. **Loading:** placeholder slips that fade between .55 and 1 opacity.
- **Sign-in:** a bare form, max 360px wide, centred. No card.
- **Latency page** (`latency.html`, developer-facing): max 760px. One focal number (voice-to-voice p50, 56/650, haldi when over budget) with a 14px ink-3 meta line, then a slip-surface table: stage, p50 (ink, haldi + 600 when over budget), p90 and budget (ink-3), and a 4px hairline bar whose fill is p50 ÷ budget (ink-3, haldi when over). The total row sits under a dashed rule. Bars hide below 640px. Linked from nowhere on the shopkeeper's page; its header has a quiet "Orders" link back.

## Motion

- Easing `--out: cubic-bezier(.23, 1, .32, 1)`. Animate `transform` and `opacity` only; never `transition: all`.
- Press `scale(.97)` over 120ms. Card moves between lanes use FLIP over 300ms. An arrival slides up 8px and fades in.
- Arrival glow: a `::before` overlay (haldi wash + ring) that holds, then fades over 6s; `--arrival-delay` keeps it from restarting on re-render (`ARRIVAL_MS` in `app.js` must match).
- `prefers-reduced-motion`: animations off, the arrival overlay stays at a static .6 opacity.

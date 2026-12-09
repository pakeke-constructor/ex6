# complete map of Claude-in-Chrome (MCP) tools, as reference for ex6 custom web tools
status: parked
priority: 2
created: 2026-12-01 21:00

Reference doc, not a task.

Source: tool schemas loaded via ToolSearch in Claude Code (2026-12-01) + a live test on example.com.
"Observed" = verified live. Everything else is from schema/descriptions.

## Architecture
- Claude Code = MCP client. `claude-in-chrome` MCP server bridges to the Chrome extension in the user's real Chrome profile (real cookies/logins).
- Agent loop lives in the client. Extension = hands/eyes only.
- Multiple Chrome browsers can be connected to one account -> browser selection tools.
- **Tab groups**: each session gets its own Chrome tab group (own window). Tools can only touch tabs in *this session's group*. That's how parallel sessions (e.g. the side-panel extension + Claude Code) don't collide. Closing the last tab auto-removes the group (observed).
- Per-site permissions are enforced by the extension, per tool call (also per item inside a batch).

## Token optimizations (the interesting bits)
1. **Deferred tool schemas**: only tool *names* sit in context. `ToolSearch("select:a,b,c")` pulls full schemas on demand. Server instructions push loading everything you need in ONE ToolSearch call (each call = a round-trip).
   - Instructions name a "core set": tabs_context_mcp, navigate, computer, read_page, tabs_create_mcp, tabs_close_mcp. Debug/forms/gif/js are added per task.
2. **browser_batch**: N actions sequentially in one round-trip, stopping at the first error. The harness actively nags after a single non-batched call: "Prefer browser_batch...". Outputs come back tagged `[tool] ...`, with images interleaved.
3. **Screenshot `scale`** (0.1-1): 0.5 = ~1/4 tokens. Coordinates stay in the full-res frame, and the result reports the frame: `0.3-scale view; coordinate frame: 1536x674` (observed). So the model reasons on a tiny image but clicks in real coordinates.
4. **`zoom` action**: screenshot just a region (x0,y0,x1,y1); combines with `scale`. Cheap way to inspect small UI pieces instead of a full screenshot.
5. **Text over pixels**: `read_page` (a11y tree with refs), `get_page_text` (article-ish plain text), `find`. All much cheaper than screenshots.
6. **read_page limits**: `filter: "interactive"`, `depth` (default 15), `ref_id` (subtree only), `max_chars` (default 50000, truncates at a line boundary and reports full size).
   - Observed: `generic` node text truncated to ~100 chars per node.
   - Observed: `interactive` filter **only returns in-viewport elements**. Off-screen link -> empty result; after `scroll_to` it appears. `all` includes off-screen.
7. **Refs** (`ref_N`): stable ids from read_page/find, usable in click/scroll_to/hover/form_input/file_upload/upload_image. Observed: stable across calls on the same page (ref_7 stayed ref_7). Avoids screenshot->coordinate guessing entirely.
8. **find is lexical, not semantic (observed)**: "1 element shares words with the query". Word overlap ranking, max 20 results, and it annotates `(off-screen)`. "button that links to IANA documentation" returned 4 hits by shared words. No LLM call on the extension side (at least in this version).
9. **Console**: `pattern` regex filter (instructions: always pass one), `onlyErrors`, `limit` (100), `clear` (read-and-clear, avoids dupes). Current domain only.
10. **Network**: `urlPattern` substring filter, `limit`, `clear`. Auth values shown as REDACTED. Observed: **tracking only starts on the first call**, so the first read on an already-loaded page is empty (it says so); reload/navigate, then read. Cleared on cross-domain navigation.
11. **Tab-context footer**: every result appends a `Tab Context:` block (executed tabId + available tabs). Costs a few tokens per call, but it keeps the model from using stale tab ids without extra calls.
12. **navigate auto-bootstraps**: standalone navigate with no tabId calls `tabs_context_mcp{createIfEmpty:true}` itself and appends the tab list. Saves a round-trip at session start. (Not inside a batch: there, tabId is required.)
13. **`action_summary` param** on mutating actions (clicks, type, key, drag, form_input): a few words stating the effect. Used for permission UI/logging/GIF labels. No secrets allowed.
14. **javascript_tool REPL semantics**: top-level await, last expression returned (no `return`), result JSON-pretty-printed (observed). It's the escape hatch for anything the other tools can't do.
15. **Behavioural guardrails in instructions** (prompt text, not code): never trigger alert/confirm (they block the extension), stop after 2-3 failures, never reuse tab ids from another session, close tabs you created.

## Tools

### Session / browsers / tabs
| tool | params | notes |
|---|---|---|
| `tabs_context_mcp` | `createIfEmpty?` | Lists tabs in this session's group. createIfEmpty -> new window + group + empty tab. Must call at least once first. |
| `tabs_create_mcp` | - | New empty tab in the group. You own it, so close it. |
| `tabs_close_mcp` | `tabId` | Only group tabs. Last tab -> group auto-removed. |
| `list_connected_browsers` | - | deviceId, name, platform, isLocal (weak hint), onThisComputer, inUse. Only needed if several are connected and none is selected. |
| `select_browser` | `deviceId` | Pick a browser silently. |
| `switch_browser` | - | Broadcasts a "Connect" prompt to every connected Chrome and waits up to 2 min for the user to click. |
| `resize_window` | `width, height, tabId` | Responsive testing. |

### Navigation / reading
| tool | params | notes |
|---|---|---|
| `navigate` | `url, tabId?` | url `"back"`/`"forward"` for history (needs tabId). No protocol -> https. |
| `read_page` | `tabId, filter?(interactive\|all), depth?, ref_id?, max_chars?` | a11y tree: `role "name" [ref_N] href=...` + `Viewport: WxH`. |
| `get_page_text` | `tabId` | Header: Title / URL / `Source element: <body>` (picks the main content element), then plain text. |
| `find` | `query, tabId` | Lexical match -> refs, <=20 results. |

### Acting
| tool | params | notes |
|---|---|---|
| `computer` | `action, tabId, coordinate?, ref?, text?, modifiers?, repeat?, scroll_direction?, scroll_amount?, start_coordinate?, region?, duration?, scale?, save_to_disk?, action_summary?` | Actions: left/right/double/triple_click, type, key, screenshot, wait (<=10s), scroll (ticks, default 3, max 10), left_click_drag, zoom, scroll_to (ref), hover. Clicks accept `ref` instead of coordinate. `key`: space-separated keys, `ctrl+a`, `repeat` 1-100. Page-zoom shortcuts error out (use zoom). Screenshots return an ID (`ss_...`) used by upload_image. `save_to_disk` only when sharing with the user. |
| `form_input` | `ref, value(str\|bool\|num), tabId, action_summary?` | Sets the value directly (checkbox=bool, select=value or text). No clicking/typing. |
| `file_upload` | `paths[], ref, tabId` | Sets files on an `<input type=file>` by ref. Never click file inputs (native picker is invisible). Only files shared with the session, <10MB total. |
| `upload_image` | `imageId, tabId, ref? \| coordinate?` | Uploads a *screenshot* (by ID, expires in minutes) to a file input (ref) or drag-drop target (coordinate). Not user files. |
| `javascript_tool` | `action:"javascript_exec", text, tabId` | Runs in the page context. REPL semantics. |
| `browser_batch` | `actions: [{name, input}]` | Sequential, stops on first error, can't be nested, permission checked per item. Coordinates in a batch refer to the screenshot taken *before* the batch. |

### Debugging / recording
| tool | params | notes |
|---|---|---|
| `read_console_messages` | `tabId, pattern?, onlyErrors?, limit?, clear?` | Output: `[n] [time] [LOG]\nmsg`. |
| `read_network_requests` | `tabId, urlPattern?, limit?, clear?` | url / method / statusCode. No bodies. Starts tracking on first call. |
| `gif_creator` | `action(start_recording\|stop_recording\|export\|clear), tabId, download?, filename?, options?` | Group-scoped. Screenshot right after start and right before stop for first/last frames. Export via download or drag-drop to a coordinate. Options: click indicators, drag paths, action labels, progress bar, watermark, quality 1-30 (default 10). |

## Observed output shapes (for designing ex6 equivalents)
```
[read_page] link "Learn more" [ref_7] href="https://iana.org/help/example-domains"
Viewport: 1536x674
[find] 1 element shares words with the query:
ref_7 link "Learn more" (off-screen)
[computer:screenshot] Successfully captured screenshot (461x202, jpeg) - ID: ss_21255996h — 0.3-scale view; coordinate frame: 1536x674.
[read_network_requests] 1. url: https://example.com/?x=1 / method: GET / statusCode: 200
```

## Takeaways for ex6 custom web tools
- Ex6 tools are explicit and in context, so deferred schemas aren't needed: just give an agent a small tool set (e.g. navigate/read/find/act/js) instead of 20.
- Biggest wins to copy: **refs** instead of coordinates, **batching** (one tool call, a list of actions), **text-first reading** with char limits and subtree reads, **scaled/zoomed screenshots** with full-res coordinates, **filters on logs** (regex + clear).
- Possible simplification: one `browser(actions=[...])` tool covering everything, like browser_batch, with JS as the escape hatch.
- Backend decision: **CDP directly** (not the extension).

## CDP micro-optimizations (for our implementation)
Mostly from CDP/Chrome/model knowledge, NOT yet verified live. Items marked (!) are the ones that bite hardest.

### Launch / setup
- (!) Chrome 136+ ignores `--remote-debugging-port` on the **default** profile. Use a dedicated `--user-data-dir` (log into sites there once; it persists).
- Pin the viewport: `Emulation.setDeviceMetricsOverride{width:1280,height:800,deviceScaleFactor:1,mobile:false}`. Gives deterministic screenshots and a fixed coordinate frame.
- (!) **DPR trap**: on a HiDPI/scaled Windows display, screenshots are `deviceScaleFactor`x bigger than CSS px, but `Input.dispatchMouseEvent` takes CSS px. Forcing DPR=1 removes the mismatch; otherwise divide.
- Background tabs get throttled (timers, rAF). Screenshots can stall and pages lie half-loaded. Use `Emulation.setFocusEmulationEnabled{enabled:true}` + `Page.setWebLifecycleState{state:"active"}`, or `Page.bringToFront`.
- Enable `Network`, `Runtime`, `Log`, `Page` **on attach**, into ring buffers, so the "tracking starts on first call" gap doesn't exist.
- Isolation per agent: `Target.createBrowserContext` (incognito-like, own cookies) or just own tabs. One CDP session per agent ctx.

### Screenshots (the big token sink)
- Claude image cost ≈ `w*h/750` tokens. Images past the model's max (long edge ~1568px / ~1.15MP on most models; check per model) get downscaled server-side anyway, so you pay bandwidth for nothing. **Pre-shrink** with core's existing `max_image_bytes`/resize path (commit f98030a).
  - 1280x800 ≈ 1365 tok. 640x400 ≈ 340 tok. Default to roughly half, and let the model ask for `zoom` when it needs detail.
- `Page.captureScreenshot{format:"jpeg",quality:60-80,optimizeForSpeed:true}`. JPEG vs PNG doesn't change tokens, only bytes and latency. `clip{x,y,w,h,scale}` does region and zoom capture in one call, with no Python resize.
- (!) **Coordinate frame**: two options.
  - (a) The extension's way: the model sees a scaled image but clicks in full-res coordinates (the result tells it the frame). It has to do mental multiplication, which is error-prone.
  - (b) The model clicks in **the pixels of the image it saw**, and the tool maps back (`x * full_w / img_w`). Anthropic's computer-use guidance does it this way.
  - **Prefer (b).** Keep the scale factor per screenshot ID or "last screenshot" so a later zoom doesn't corrupt mapping. Zoom images need their own offset+scale mapping.
- **Prune old screenshots from history**: they cost tokens every turn. Keep the last 1-2 images and replace older ones with `[screenshot ss_12 removed]`. ex6 can do this cleanly via `edit_messages`/`after_tool_calls`. Note this invalidates the cache from that point, so prune in chunks (e.g. every N screenshots), not every turn.
- Optional **set-of-marks**: overlay small `[12]` ref labels on interactive elements before capture (inject CSS/div, capture, remove). The model then says `click ref 12` from vision, so no coordinate guessing at all. Big reliability win on dense UIs.
- Optional: inject `*{animation:none!important;transition:none!important;caret-color:transparent!important}` for stable shots.

### Refs / element targeting
- Inject a JS walker that tags interactive elements with `data-ex6-ref=N`, or use `DOM.getDocument{pierce:true}` + `backendNodeId` as ref (stable for the life of the node, invalid after navigation).
- (!) Refs go stale on navigation and re-render. Error clearly (`ref_7 stale: page navigated, re-read`), never click whatever is now there.
- Click by ref: `DOM.scrollIntoViewIfNeeded` -> `DOM.getContentQuads` (handles transforms better than getBoxModel) -> click the quad center. Then **hit-test**: `DOM.getNodeForLocation` at that point must be the element or a descendant. Otherwise report "covered by <cookie banner/modal>". This catches the #1 silent failure.
- Pierce shadow DOM + same-origin iframes. Cross-origin iframes (OOPIF) need `Target.setAutoAttach{autoAttach:true,flatten:true}` and their own sessions, plus frame offsets for coords.
- Visibility: in-viewport vs off-screen flag per element (like the extension's `(off-screen)`). Skip `aria-hidden`, `display:none`, 0-size.

### Reading pages (token-cheap text)
- An a11y-tree-ish compact format, one line per node: `button "Save" [12]`. Collapse wrapper `generic`s with a single child; drop empty nodes. Usually beats the raw `Accessibility.getFullAXTree` (huge, slow) by 5-10x.
- Truncate per-node text (~100 chars), and give `max_chars` + subtree (`ref`) reads.
- Shorten hrefs: same-origin -> path only; drop tracking query params (`utm_*`, `fbclid`...). Long URLs are surprisingly expensive.
- `get_page_text`: Readability-style main-content pick (largest text-dense element) -> markdown-ish (headings, lists, links as `[text]`). Collapse whitespace.
- (!) **Diff after actions**: after click/type, return only what changed (URL/title change, new/removed nodes near the target, new dialogs, focused element) instead of a full re-read or screenshot. Probably the single biggest token saver for multi-step flows.
- `find`: lexical word overlap is fine and free (that's what the extension does). Rank by overlap + interactive + in-viewport.

### Input
- Text: `Input.insertText` for strings (fast, fires `input` events, React-safe). `Input.dispatchKeyEvent` only for special keys/shortcuts.
- (!) Setting `.value` via JS does NOT update React/Vue state. If done in JS, use the native setter (`Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,v)`) + dispatch `input` and `change`.
- Selects: set the value + dispatch `change` (native dropdowns can't be clicked reliably via screenshots).
- Scroll inside nested containers: `Input.dispatchMouseEvent{type:"mouseWheel"}` **at the container's coordinates**, not window.scrollBy.
- File inputs: `DOM.setFileInputFiles{files,backendNodeId}`, no picker.

### Waiting (replaces sleeps)
- After an action, wait for whichever comes first: navigation `Page.loadEventFired` / lifecycle `networkIdle`, or **DOM quiet** (MutationObserver with no mutations for ~300ms), with a cap of ~5s. Then return the observation. Kills most `wait 2s` calls and flaky "clicked too early" failures.
- Track in-flight requests from Network events, which gives a cheap "network idle" without lifecycle events.

### Dialogs
- (!) Subscribe to `Page.javascriptDialogOpening`. Auto-handle with `Page.handleJavaScriptDialog` (policy: dismiss, or accept for `beforeunload`) and report the dialog text in the next tool result. That removes the extension's "never trigger alerts" problem entirely.

### Console / network
- Ring buffers from attach. Read filters: regex, errors-only, `since_last_read` (like the extension's `clear`, but non-destructive per ctx).
- Include `Runtime.exceptionThrown` (uncaught errors) with a short stack. Very useful for dev loops.
- Network: method/status/url/type/size/ms; bodies on demand via `Network.getResponseBody{requestId}`, truncated. Redact `Authorization`/`Cookie`.

### Tool shape
- Few tools, batched: e.g. `browser(actions=[...])` returning one combined observation. Stop at the first error, and report which index failed.
- Every result ends with a terse status line (`tab 2: Example Domain — example.com/?x=1`) instead of the extension's full tab list.
- JS escape hatch with REPL semantics (`Runtime.evaluate{awaitPromise:true,returnByValue:true,replMode:true}` gives top-level await and last-expression return for free).

## Specialist mini-agents (use them!)
`models.LUNA_LATEST` (gpt-6-luna: $0.1/$0.5 per M, 1M ctx) is near-free, and goes through the ChatGPT subscription (codex backend), which is ~99% unused. Web pages are exactly the large, low-value token clumps a cheap model should eat before the main agent sees them.
Existing precedent: `tool_summaries.py` (SUMMARY_MODEL = luna) and `_llm_one_shot` in `commands.py` (/cm). Reuse that one-shot pattern; don't build a framework.

Ideas, roughly by payoff:
- **Threshold compression**: if `page_tokens > THRESHOLD` (e.g. 4-8k), luna compresses before returning. The main agent gets a compact version + a note (`[compressed by luna from 23k tok; read(raw=True) for full]`). Raw is always available via a flag, so nothing is hidden (ex6 ideology).
- **Goal-directed extraction**: tool takes an optional `goal`/`question` (`read_page(goal="find pricing for the pro tier")`). Luna reads the full page and returns only relevant parts + refs. Far better than blind summarisation; the main agent states its intent in one string.
- **find, upgraded**: lexical match first (free); if it's ambiguous or empty, luna picks refs from the compact tree given the query. A semantic find for fractions of a cent.
- **Action observations/diffs**: luna condenses a big post-action DOM diff into 1-3 lines ("modal 'Confirm delete' opened, buttons [41] Cancel [42] Delete").
- **Console/network triage**: 500 log lines -> luna -> "3 distinct errors: ...". Same for network: "POST /api/save 500, body: {error: 'invalid token'}".
- **Screenshot captioning (maybe)**: luna (if vision-capable on this backend) describes a screenshot in text, so the main agent can skip the image tokens on routine steps. Main agent requests the real image only when needed. Needs testing: vision quality and cost vs. just a shrunk image.
- **Multi-page research subagent**: a whole luna-run browsing ctx (fork-style, like explore_agent) that navigates, reads N pages, and returns a briefing. Main agent never sees raw pages.

Rules of thumb:
- Luna output must keep **refs** (`[12]`) so the main agent can still act on what luna surfaced.
- Always show in the tool row that compression happened + token in/out (e.g. `read_page 23k→1.2k (luna)`), consistent with "every token explicit".
- Cache luna results per (url, content-hash, goal) in `ctx.data_volatile` so re-reads are free.
- Luna latency adds up in tight action loops. Only compress past the threshold; small results pass through raw.
- Watch for luna dropping critical detail (exact numbers, error text). Prompt it to quote verbatim and not paraphrase values.

## Read-only mode + safety
Agents should be able to browse **read-only** (research, docs, debugging) or **read-write** (driving apps). Safety comes from enforcement where possible, not just prompting.

### Tool groups (mirror READ/WRITE in agents.py)
- `WEB_READ`: navigate, read_page, page_text, find, screenshot/zoom, console/network read, tabs.
- `WEB_WRITE`: click, type, key, form, file upload, drag, JS exec.
- A read-only agent simply never gets `WEB_WRITE` tools (explicit, visible in its system prompt / tool list).

### Enforcement at the CDP layer (read-only agents)
Tool selection alone isn't enough: a GET link can still log out, unsubscribe or delete, and JS can do anything. So:
- **Block mutating requests**: `Fetch.enable{patterns:[{urlPattern:"*"}]}` -> `Fetch.failRequest` for any method != GET/HEAD/OPTIONS. This catches forms, fetch/XHR POSTs, beacons. Real enforcement, independent of what the model does.
- **No JS exec** in read-only. Even "read" JS can mutate, and we can't verify intent. If needed, offer a restricted `eval_readonly` that runs in an isolated world (`Page.createIsolatedWorld`) and still sits behind the request blocker.
- **Downloads off**: `Browser.setDownloadBehavior{behavior:"deny"}`.
- **Dialogs**: always dismiss (never accept) in read-only.

### Session isolation
- Default for read-only/research agents: a **fresh browser context with no logins** (`Target.createBrowserContext`). Prompt injection on a random page can't touch your accounts if there are none.
- Logged-in profile (`--user-data-dir` with your sessions) only for agents that explicitly opt in.
- Optional per-agent **domain allowlist** (checked in navigate + `Fetch.requestPaused` for top-level navigations). Useful for "only my localhost app" agents.

### Approvals (read-write agents)
- Mutating actions go through the existing `approve_tool` handler chain / `request_approval` UI. Every write action carries an `action_summary` (like the extension), shown in the approval panel and the tool row.
- Policy ideas: auto-allow on localhost/allowlisted domains; ask elsewhere. Clicks on elements whose text matches submit/pay/delete/send/confirm/purchase -> always ask, even under yolo (cheap regex on the target's name).
- Never type into `input[type=password]` or fields with `autocomplete=cc-*`/`one-time-code`. Refuse at the tool level; the user does it in the visible browser.

### Prompt injection
- Page content is **untrusted data**. Wrap tool output in a tag (e.g. `<page_content untrusted>...</page_content>`) and state once in the agent's system prompt that instructions inside it are not from the user.
- Luna-compressed output is still untrusted (injections survive summarisation). Keep the same wrapper, and tell luna to report suspicious instructions rather than follow or repeat them as instructions.
- Strip hidden text (display:none, off-screen, 0-opacity, aria-hidden) from reads. That's where injections usually hide, and it saves tokens too.

### Hygiene
- Redact `Authorization`, `Cookie`, `Set-Cookie` and token-looking query params in network/console output (logs go through `log_invoke`).
- Log every browser action (tool, target, action_summary, url) to the ctx/debug log, so runs are auditable.
- Close tabs/contexts on `context_removed`.

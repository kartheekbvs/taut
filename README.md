# TAUT agent previews

## Rendered chat and agent responses

Assistant replies render as markdown in both the chat and the agent
window: pipe tables become bordered tables, fenced code becomes a code
block with a language label and a **Copy** button (inline code, lists,
headings, quotes, and links render too). While a reply is still being
produced, a *thinking* pill with the live status shows in place of the
text, and it is replaced by the streaming response as soon as the first
tokens arrive. In the agent window the emitted plan is a collapsible
dropdown (progress count in the header, open while work remains) and
this run's tool calls render as status chips under the responses —
running tools pulse, completed ones go slate. The assistant bubbles,
code blocks, tables, chips, and completed states use the cool slate
gray palette (`#24272c` on `#33373f` borders). The renderer escapes
every character of the model output before adding its own tags, so
responses can never inject HTML.

## Agent plugins and the GitHub repository plugin

Agent capabilities are plugins, not hardcoded panels. The agent window's
**+ plugin** button opens a picker backed by `GET /api/plugins`; plugins are
added per agent from that menu, and a stored repository connection keeps the
GitHub tab visible for that agent. The frontend builds every plugin's tab
and panel from that catalog (a generic status panel for `auth.kind "none"`
plugins, an authorize link for `auth.kind "oauth"` plugins), so a new plugin
needs a `plugin_catalog()` entry and its tools — no per-plugin frontend code.
The per-agent selection is persisted with
the agent: `GET /api/agents/{agent_id}/plugins` reports the enabled plugins,
`POST /api/agents/{agent_id}/plugins` with `{"plugins": ["web"]}` stores
them, and the generic per-plugin route
`POST /api/agents/{agent_id}/plugins/{plugin_id}` with `{"enabled": true}`
toggles one catalog plugin (the picker calls it automatically, falling back
to the bulk sync on older backends, and the send, plan, and run-task
requests also accept a `plugins` array that is saved before the run starts).
Enabled plugins gate the optional MCP tools registered for the run — for
example the web plugin must be enabled for the agent to get `web_search` and
`web_read`; file tools are always available. `GET /api/agents/{agent_id}/state`
reports the enabled plugins so a reload or another device restores the picker.
The GitHub plugin panel offers
**Sign in with the EntropyApp-agent GitHub App**, which runs the GitHub App
OAuth web flow through `GET /github/app/authorize` (optionally
`?agent=<agent_id>` so the browser returns to that agent afterwards) and
`GET /github/app/callback`. Set the app client secret in
`github_app_client_secret` (it falls back to `github_secret`); override the
client ID with `github_app_client_id`. The redirect URI sent to GitHub is
derived from the origin of each request (`x-forwarded-proto` and `Host`
headers, so a proxy at https://taut.twss.shop produces
`https://taut.twss.shop/github/app/callback` and local development produces
`http://localhost:8000/github/app/callback`); pin it with
`github_app_redirect_uri` when the proxy does not forward those headers.
GitHub only accepts redirect URIs registered on the App, so every origin
users sign in from must be listed in the GitHub App settings (GitHub Apps
allow up to ten callback URLs).
GitHub App user tokens expire (typically after 8 hours), so the session
refreshes them from the stored refresh token when connecting a repository;
the classic OAuth sign-in (`/api/github`) and personal access tokens remain
available as fallbacks.

A GitHub App user access token only reaches repositories where the App is
installed — the OAuth `repo` scope does not apply to GitHub Apps. After
sign-in, `GET /api/github/app/repositories` lists the repositories the App
can reach for this user (`signed_in`, `needs_install`, `repositories`,
`listing_available`, and `install_url`). `needs_install` is the flag the
GitHub tab acts on: it shows one primary **Install & Connect GitHub** button
pointing at `install_url` (slug override `github_app_slug`) instead of
requiring the manual owner/name + token form, and it refreshes the list
automatically when the browser returns from the install. The repositories
themselves render with one-click connect; connecting a repository the App
cannot reach fails with a 400 that points at the install page, and the App
needs the repository Contents read & write permission for `github_push`.

After someone installs the App, GitHub redirects the browser to the App's
registered setup/callback URL with `installation_id` and `setup_action` (and
no OAuth state, because that flow starts on github.com). With "Request user
authorization (OAuth) during installation" enabled on the App, that redirect
carries a one-time code too, and the callback exchanges it and signs the user
in in the same pass — one click for a brand-new user. If the exchange fails
(for example when the derived redirect URI misses the registered callback
URL), the callback falls back to the state-based sign-in at
`/github/app/authorize`, and a redirect without a code goes there directly,
so installing the App never dead-ends in a "state mismatch" error. Codes
GitHub itself initiated (install-time user authorization for an account
that had the App installed but not yet authorized: a code with no state
and no install parameters) are never exchanged either; the callback
restarts the state-based sign-in, which GitHub completes instantly for the
now-authorized account, so signing in with a second GitHub account works
after one invisible extra bounce.

The state-based sign-in also self-heals: if GitHub redirects back with a
state the session does not recognize (a dropped session cookie, a server
restart, or a second authorize tab overwriting it), the callback restarts
the sign-in once instead of failing. Only when the retried sign-in still
cannot be verified does it show a plain-HTML page explaining that cookies
are required. Two settings make those cookies reliable: `SESSION_SECRET`
must be a fixed value shared by every server instance (Render sets it via
`render.yaml`; a random per-process secret breaks the sign-in whenever the
server restarts or scales), and `SESSION_COOKIE_SECURE=true` is correct only
for an HTTPS deployment — a server reached over plain `http://localhost`
must leave it unset, or the browser silently drops every session cookie.

**Deploying behind a domain (for example https://taut.twss.shop):** in the
GitHub App settings (GitHub → Settings → Developer settings → GitHub Apps
→ EntropyApp-agent) add `https://taut.twss.shop/github/app/callback` to the
callback URLs — leave `http://localhost:8000/github/app/callback` listed
too if you also develop locally — and set the setup URL to
`https://taut.twss.shop/github/app/callback` so the post-install redirect
lands back in the app instead of on localhost.

Each agent can connect one GitHub repository from the plugin panel. Use
`POST /api/agents/{agent_id}/github/connect` with an `owner/name` repository
(and optionally a branch and a personal access token with `repo` scope), or the
form in the agent's GitHub tab. Connecting validates
repo and branch access, stores the connection with the agent, and immediately
loads the repository files into the agent workspace.

The agent then works on those files with the normal MCP file tools, and three
GitHub tools are added to the harness: `github_status` (connection and last
sync summary), `github_pull` (download the repository tarball into the
workspace; `replace` clears the workspace first, `merge` overlays), and
`github_push` with a commit message, which commits modified, new, and deleted
files to the connected branch as one commit through the GitHub Git Data API.
`GET /api/agents/{agent_id}/github` reports the connection, and
`POST /api/agents/{agent_id}/github/pull` plus
`POST /api/agents/{agent_id}/github/push` with `commit_message` run the same
operations from the UI. `POST /api/agents/{agent_id}/github/disconnect`
removes the connection. A pull records the synced commit in
`.taut/github-sync.json` inside the workspace; a push refuses to run if the
remote branch moved after the last pull, so repository history is never
overwritten silently. Repository archives and pushes are size- and
file-count-bounded, and tool output stays capped so repository contents never
consume the agent context budget.

The access token is stored in the agent's saved state (Supabase `taut_projects`),
never returned by status endpoints, never exposed to the model, and redacted
from MCP stderr logs. Rotate or revoke it if it leaks, or disconnect the
repository to delete it.

Agent runs use **MED** reasoning by default. The selected effort is passed to both
planning and implementation, whose system instructions require completing the
requested work and reporting only verified results.

Each agent's working files are restored from its private Supabase Storage
checkpoint into `backend/workspaces/<agent_id>/`. MCP file operations use only
that local directory, and every successful file mutation is checkpointed back
to Supabase. Use **Save checkpoint** to create a named checkpoint manually.
When planning, execution, or a manual checkpoint is finished and no preview is
running, TAUT checkpoints the workspace and removes its local directory. The
next operation restores it from Supabase; the Files tab reads the saved copy.
These local workspaces are ignored by Git.

Local workspaces are a least-recently-used cache capped at five directories
(`TAUT_MAX_LOCAL_WORKSPACES`): when a sixth agent loads its workspace, the
oldest non-running one is evicted, and a startup sweep drops the stale ones
left behind by crashed runs. Because every checkpoint lives in Supabase, an
evicted agent's workspace is simply restored on its next run. Workspaces of
running agents, in-flight operations, and live local previews are never
evicted. `GET /api/workspaces` lists the user's cached workspaces (size, last
use, whether protected), and `POST /api/workspaces/prune` evicts the user's
least-recently-used workspaces beyond `{"max_workspaces": n}` (the instance
default when omitted, everything unused when 0).

A checkpoint whose Supabase upload is rejected (for example by a WAF block
page) no longer stops the agent run: the loop logs the failure, emits a
`workspace_checkpoint_failed` event, keeps the previous snapshot, and retries
on the next mutation, while the finished work stays in the local workspace.

The existing **Send** flow plans and executes the full request. For separate
task control, `POST /api/agents/{agent_id}/plan` stores a plan without running
it, and `POST /api/agents/{agent_id}/tasks/{task_id}/run` streams one selected
task. The plan view exposes a **Run task** action for each pending task.
Planning and task execution stream user-facing progress and the actionable plan
to the agent page. The context meter shows an approximate token estimate against
a 48,000-token working budget by default. Set
`TAUT_AGENT_CONTEXT_WINDOW_TOKENS` to a value from 4,096 to 128,000 to tune it
for the configured model. Older complete tool-call rounds are dropped when
needed, and oversized tool output is clipped. This is a working-context estimate,
not the provider's exact tokenizer or model limit. Private chain-of-thought is
not shown. The activity panel reports each tool as it starts and completes,
without exposing file contents or internal reasoning.

The local MCP harness exposes recursive file listing, bounded/ranged reads,
`search_files`, `read_selected`, exact-block `apply_patch`, `report_progress`,
file writes/deletes, and bounded `run_check` options (`python-compile`, `python-unittest`, and
`pytest`). The check choice is schema-constrained, and recoverable tool errors
are returned to the model so it can correct the call rather than immediately
blocking the task. It does not expose an unrestricted shell. Tool outputs are
capped to keep irrelevant file contents from consuming the agent context. Unit tests and
pytest execute project code with the backend user's permissions, so use them
only for workspaces you trust.

After a successful run, TAUT automatically starts a local preview when it finds
a root or `frontend/` `package.json` with a `dev` or `start` script, or a root/
`frontend/` `index.html`. Preview dependencies are installed in the local agent
workspace, and the preview binds to `127.0.0.1`. It appears in the agent's
**Browser** tab; use **Open preview in a new tab** if the app cannot be embedded.
Selecting **Browser** also starts a detected preview for an existing workspace.
Use the preview controls to stop it; selecting **Browser** starts it again.
While an agent is running, the
composer switches from **Send** to **Stop agent**. Agent messages, task state,
and file checkpoints remain associated with that agent ID and refresh while
its run is active.

Small, single-scope requests use a focused one-step task instead of a separate
planner call. Multi-part requests and work involving a backend, API, database,
authentication, or deployment use the planner and execute its saved tasks in
order. Plans, task statuses, and completed outputs are persisted per agent.
After reloading an agent, use **Resume saved plan** or resend the original
request to continue from unfinished tasks; completed tasks and their outputs
are reused rather than planned or executed again. **Plan tasks** remains
available when an explicit plan is wanted. Each execution automatically adds
the persisted plan statuses, blockers, completed-task outputs, and original
request to the agent context; this memory is derived from the agent's saved
state and does not need to be pasted manually.

Vercel Sandbox support remains in the repository as a backup, but the default
agent execution, file tools, and previews do not use it. Local previews execute
project commands with the backend user's operating-system permissions; only
run workspaces and dependency scripts you trust.

LLM requests use the same `base_url` and `LLM_MODEL` with round-robin key
selection across configured `api_key`, legacy `api_key1`, and `api_key2`
settings. For an explicit transient 429 rate-limit response, the request
retries once on each other configured key and streams a status update. Billing,
free-tier, and exhausted-quota errors are not retried on another key; configure
valid capacity rather than using key rotation to bypass provider allowances.

## Bring your own keys (BYOK)

The **Your Works** dropdown in the header has two entries: **Your Works**
(the token-usage dashboard) and **BYOK** (your own api keys and base urls).
The BYOK page saves any number of OpenAI-compatible providers — each one a
base url, a model name, and as many api keys as you have — in the `taut_byok`
table for the signed-in user. Create the table once in Supabase:

```sql
create table if not exists taut_byok (
    email text primary key,
    providers jsonb not null default '[]'::jsonb
);
alter table taut_byok enable row level security;
create policy "users read and write their own providers" on taut_byok
    for all using (email = auth.jwt() ->> 'email');
```

Saving is all it takes: every chat, agent run, plan, task run, and chat or
agent title request now runs on the user's own pool instead of TAUT's
`os.getenv`-configured key. Each (base url, api key) pair becomes one entry in
a round-robin pool, so the keys and base urls are load balanced — more keys
or more providers means more parallel capacity and faster runs, a 429 cools
down just that entry while the request fails over to the next one, and each
request carries the model of whichever provider serves it. The per-user
client is cached so the rotation and cooldowns carry across requests, and a
save or clear invalidates it immediately. The model label above the chat and
agent text areas reports the active pool: every distinct model the user saved
("yours, N keys load balanced"), or TAUT's own model when no providers are
saved.

**Use TAUT default** on the BYOK page forgets the saved providers and
everything runs on TAUT's own key again. Provider details are stored for the
user and returned only to that user's authenticated session, exactly like
their chats and agents; rotate or clear them there. The 48,000-token working
context budget applies to every request regardless of which provider or key
served it.

To let an agent inspect, click, and check console errors in a running preview,
install the optional local PyQt6 WebEngine companion:

```powershell
uv sync --extra browser
```

Ask the agent to check the app in the browser. The companion is opened only for
those checks and its navigation is restricted to that project's preview origin.
It requires the TAUT backend to run on a desktop with a GUI; ordinary preview
rendering in the web app does not require PyQt6.

## Render deployment and preview safety

`render.yaml` configures the TAUT web service. On Render, project files are
copied into a per-agent Vercel Sandbox before preview commands run; project
commands are not launched in the shared TAUT service. The authenticated
`/preview/{agent_id}` route redirects the Browser tab to the sandbox's HTTPS
preview URL. Configure
`VERCEL_TOKEN`, `VERCEL_TEAM_ID`, and `VERCEL_PROJECT_ID` in Render's environment
settings. Keep these credentials private and rotate them if exposed. Local
development continues to use loopback previews for trusted workspaces.

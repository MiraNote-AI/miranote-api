# accounts (port 8007)

Users, sessions, subscriptions and the AI usage ledger for the paid flow
(api #95). Design: `docs/specs/2026-11-06-accounts-and-subscriptions-design.md`
(#99). Step 1: the tier 1 schema (section 4.1) as Alembic migrations, and
a FastAPI service with `/health`. Step 2: Sign in with Apple and our own
tokens (section 3). Step 3: entitlement, the AI usage ledger and its caps
(section 6), used by the AI services through `ai_auth.py` at the repo root.
Step 5: subscription sync from the app and App Store Server Notifications
V2 (section 5). Step 6: account deletion, the purge and retention jobs
(section 7). Step 8: tier 2 taste events and their switch (section 4.2),
off unless `TASTE_EVENTS_ENABLED=1`. Collaboration v0 (api #173): the
`shared_*` tables of the [collaboration design](https://github.com/MiraNote-AI/.github/issues/40#issuecomment-7521404752)
(MiraNote-AI/.github#40), section 4.1, in migration `0006` and
`sharing_models.py`. api #174: the profile, collection, member, invite link
and join routes under `/shared/*` (`sharing.py`, Sharing API below). api
#175: shared pages and their files in R2 (`sharing_pages.py`, `storage.py`),
and the hourly sweep of unused files (`purge.py`). api #176: the sync feed
(`sharing_sync.py`) and the hourly prune of its old changes (`purge.py`).
api #177: what leaves the server with a person who leaves a shared
collection, is removed or deletes their account (`sharing_purge.py`, run
by leave and remove and by the purge). api #178: reports, blocks and
suspension (`sharing_safety.py`), the moderation webhook
(`sharing_webhook.py`) and the moderation commands
(`python -m sharing_admin`). api #179: the share link's web page,
robots.txt and the universal-link file on `share.miranote.app`
(`share_site.py`, Share page below).

Stack: FastAPI, SQLAlchemy 2 (async) + asyncpg, Alembic, PostgreSQL 17.
Only standard Postgres, written for a transaction-mode pooler (no statement
cache, no session-level `SET`), so Neon's pooled URL works as is.

| table | what |
|---|---|
| `users` | one row per Apple `sub` + `apple_team_id` |
| `sessions` | our refresh tokens (hashed) |
| `subscriptions` | one row per Apple renewal chain |
| `app_store_notifications` | App Store notifications, audit and idempotency |
| `ai_usage` | one row per AI request; the only source of quotas |
| `app_attest_keys` | App Attest device keys, not linked to a user |
| `taste_events` | tier 2: the user's choices, never content (Taste events below) |
| `shared_profiles` | sharing: the display name other members see (1-40 characters); `suspended_at` for moderation (a row may hold only a suspension, with no name) |
| `shared_collections` | sharing: one shared collection (id made by the app), its owner, title (1-80) and last change number |
| `shared_members` | sharing: who is in a collection, as `owner`, `editor`, `viewer` or `removed` |
| `shared_links` | sharing: invite links (`editor` or `viewer`); the token is rebuilt from the id, never stored |
| `shared_pages` | sharing: a copy of a page in a collection, `own` or made `together`, with its version |
| `shared_assets` | sharing: one row per file in R2 (photo, sticker, backdrop, audio, page snapshot) |
| `shared_changes` | sharing: the change feed the app syncs from; ids only, no content |
| `shared_presence` | sharing: who is editing a page made together, until when |
| `shared_reports` | sharing: reports of a page or a person (App Review 1.2); `posted_at` once the moderation webhook took it |
| `shared_blocks` | sharing: who blocked whom |
| `shared_asset_deletions` | sharing: R2 deletes still to do, retried hourly |

## Setup

```bash
cd poc/accounts
python3.9 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # fill DATABASE_URL, ACCOUNTS_SIGNING_KEY, ACCOUNTS_INTERNAL_SECRET, SHARE_LINK_KEY
```

`DATABASE_URL` is required; there is no default. Neon's pooled connection
string can be pasted as is (`?sslmode=require&channel_binding=require`):
`db.py` maps `sslmode` to asyncpg's `ssl` and drops `channel_binding`,
which asyncpg does not support. `.env` is gitignored; never commit it.

`ACCOUNTS_SIGNING_KEY` is required too: the EC P-256 private key (PEM)
that signs our access tokens (see Keys below). There is no beta-token
gate on this service: every route checks its own credential.

`SHARE_LINK_KEY` is required as well (api #174): the key of the invite
links of shared collections, at least 32 characters. The service does not
start without it. Make one:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Links are rebuilt from it, never stored, so changing it kills every link
at once (the emergency switch, Sharing API below).

`R2_ENDPOINT`, `R2_BUCKET`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`
(api #175) are the R2 bucket of shared files: its S3 endpoint for the `us`
jurisdiction, `https://<account_id>.us.r2.cloudflarestorage.com` (api
#180), the bucket (`miranote-shared`; `miranote-shared-dev` for
development) and a token scoped to that bucket (Object Read & Write).
Optional: without all four the service starts, logs `shared file storage
not configured`, and the file routes answer 503 `storage_unavailable`
(Sharing API, Files).

`SHARING_REPORT_WEBHOOK_URL` (api #178) is the Discord webhook of the
private moderation channel (decision Q15): each report is posted there
(Sharing API, Reports). Optional: without it the service logs `report
webhook not configured` and reports are only stored. It must be an https
URL, or the service does not start. The URL holds the webhook's token, so
it is never logged; keep it out of commits like the other secrets.

The share page's settings (api #179) are optional: `SHARE_HOST`,
`SHARE_INSTALL_URL`, `SHARE_SAFETY_EMAIL` and `SHARE_APP_IDS` (Share page
below).

## Sign-in API

| route | body | answer |
|---|---|---|
| `POST /auth/apple` | `{"identity_token", "nonce"}` | token pair; 401; or 503 when Apple's keys cannot be fetched (retry) |
| `POST /auth/refresh` | `{"refresh_token"}` | new token pair, or 401 (sign in again) |
| `POST /auth/signout` | `{"refresh_token"}` | 204, always |
| `GET /.well-known/jwks.json` | | our public signing keys |
| `GET /me` | `Authorization: Bearer <access>` | `{"id"}`, or 401 |
| `DELETE /me` | `Authorization: Bearer <access>`, `{"authorization_code"}` | see Account deletion |

A token pair is `{"access_token", "refresh_token", "token_type": "Bearer",
"expires_in": 3600, "user_id"}`.

- `/auth/apple` verifies Apple's identity token against
  `https://appleid.apple.com/auth/keys` (cached 24 h; an unknown `kid`
  refetches at most once a minute): RS256, `iss`, `aud` =
  `APPLE_BUNDLE_ID` (default `ai.miranote.app`), `exp`, and
  `nonce` = SHA-256 hex of the raw `nonce` the app sends. Users are keyed
  by (`APPLE_TEAM_ID`, `sub`); the default team is `W7U365VR4U`. The
  authorization code is not exchanged at sign-in, no Apple refresh token
  is ever stored, no email or name either. Signing in again while the account is marked
  for deletion purges it first and creates a new, empty account (design
  7.1): its sessions go, its subscriptions and usage stay with no owner,
  and what it shared goes as in the hourly purge (Data retention).
- Access tokens: ES256 JWT, 1 h, `kid` header, `iss` `miranote-accounts`,
  `aud` `miranote`, `sub` = our user id. `current_user` in `auth.py` is the
  dependency later routes use.
- Refresh tokens: opaque, 60 days, only the SHA-256 is stored in
  `sessions`, rotated on every use. A replaced token used again within
  10 s gets a fresh pair (two refreshes in parallel at launch); after
  that it revokes the whole sign-in (every token of that family).
- Sign-out revokes the sign-in the refresh token belongs to. Access
  tokens already issued stay valid until they expire (at most 1 h).

## Account deletion

`DELETE /me` (design 7.1). Before calling it the app runs Sign in with
Apple again and sends the fresh `authorization_code` (single-use, valid
5 minutes). In one request the server:

1. sets `users.deletion_requested_at`, revokes every session of the
   user and deletes their taste events: from now on `/me`,
   `/auth/refresh`, `/events` and every AI route answer 401, even to an
   access token issued before (the unmetered AI routes, voice-to-text for
   one, ask the internal `/usage/user` on every signed-in call);
2. exchanges the code at Apple (`/auth/token`) and revokes the refresh
   token it gets at once (`/auth/revoke`), with a client secret signed by
   the Sign in with Apple key. Network errors and 5xx are tried 3 times;
   nothing is stored and there is no later retry.

| answer | meaning |
|---|---|
| `200 {"deleted": true, "apple_revoked": true}` | done |
| `502 {"deleted": true, "apple_revoked": false, "detail"}` | our data is deleted; Apple refused the code or did not answer, or the revoke failed on our side (e.g. an unusable key; the log names the error) |
| `503 {"deleted": true, "apple_revoked": false, "detail"}` | our data is deleted; no Sign in with Apple key configured |
| `401` / `422` | bad access token / no `authorization_code`; nothing deleted |

On any answer with `"deleted": true` the app signs out and shows that the
account is deleted. If Apple was not told, the user can still remove
MiraNote under Sign in with Apple in their Apple ID settings.

The purge (`purge.py`) then deletes the marked account: the service runs
it a minute after start and then every hour, `.venv/bin/python purge.py`
runs it once by hand. Each marked account is purged in its own
transaction: what it holds in shared collections first (Data retention),
then its row. An account that cannot be purged is logged by id
(`account purge failed`, with the error's type) and counted as
`users_failed`; the next pass tries it again, and the other accounts and
the retention deletes go ahead. Signing in again with the same Apple ID purges the
old account first and creates a new, empty one; its subscription has no
owner and the first Restore reclaims it (Subscriptions API below,
including the 30-day re-link limit).

Settings (`.env`, optional; without them deletion answers 503 as above):

| setting | what |
|---|---|
| `APPLE_SIWA_KEY_PATH` | the Sign in with Apple key (.p8; developer account, Certificates, Identifiers & Profiles > Keys, with Sign in with Apple enabled for the app's App ID). Keep it outside the repo |
| `APPLE_SIWA_KEY_ID` | that key's id |

## Data retention

For the privacy policy (design 7.2). Journal pages, photos, stickers,
audio, mood and the life profile are never on this server, except the
pages a user adds to a shared collection: a copy of each such page and its
files is kept as in the `shared_*` rows below (collaboration design, section
9.4). The purge and retention jobs are the same hourly pass (`purge.py`).

| data | while the account exists | after deletion | kept for | why |
|---|---|---|---|---|
| `users` (our id, Apple `sub`, team id) | kept | deleted by the purge, within 24 h | -- | sign-in |
| `sessions` (hashed refresh tokens) | deleted once expired (60 days after issue) | revoked at once, deleted by the purge | -- | staying signed in |
| `subscriptions` (Apple chain, status, dates) | kept | `user_id` set to null; Restore can reclaim the chain | 13 months after the chain's last expiry (or grace end) | refunds, disputes, tax |
| `app_store_notifications` (Apple's payload without `appAccountToken`) | never linked to a user | nothing to strip | 1 year from receipt | audit, Apple retries |
| `ai_usage` (feature, model, units, cost; never content) | kept | `user_id` set to null | 13 months from the request | quotas (at most a month back), cost reports |
| `app_attest_keys` | never linked to a user | untouched | 90 days unused | fraud prevention |
| `taste_events` (catalog ids of choices; never content) | kept while the switch is on; turning it off deletes them at once | deleted at once by `DELETE /me` | 18 months from `occurred_at` | product analytics, model comparison |
| Apple tokens from the deletion code | never stored | revoked in the request | -- | Apple's revoke requirement |
| Application logs (user id, request id; never content) | | not rewritten | 30 days | debugging |
| Backups | | not rewritten | Neon restore window (6 h on Free, 7 days on Launch) + nightly `pg_dump` in R2, 30 days | recovery |
| `shared_*` rows (pages, members, links, profiles) | kept | leaving or being removed: the person's pages and elements are deleted at once by the request; account deletion: within the hourly pass, owned collections passed to the editor who joined first or deleted, links revoked | -- | sharing |
| Shared files (R2) | kept | keys queued at once (leave, removal) or by the purge, then deleted in R2 in the hourly pass, retried until R2 confirms | -- | sharing |
| `shared_changes` (ids only, no content) | kept | | 30 days, except each live page's latest change (ids only) | sync |
| `shared_presence` (who is editing a page) | kept 45 s from the last `editing: true` | deleted with the account | deleted in the hourly pass once expired | sync |
| `shared_reports` (reason, ids, the reporter's note) | kept | user ids set to null | 1 year from the report, open or closed; deleted in the hourly pass | safety review, legal holds |

So deleted data is gone from every copy within 30 days of the purge. The
last two accounts rows rely on host jobs that are not in this repo yet
(design 9, steps 11-12: the log deletion job, the nightly `pg_dump` and the
R2 30-day lifecycle rule); the policy can state them only once those run.

The four `shared_*` rows are sharing as designed (collaboration design 9.1
and 9.4, decisions Q3 A and Q4 A), and since api #177 they are what runs
(`sharing_purge.py`):

- **Leaving or being removed** (route 7) takes the person's content out of
  that collection at once, in the request's transaction: their own pages;
  their elements on pages made together; every file they uploaded to the
  collection. A page made together that they created and that still holds
  someone else's elements passes to the one of those authors who joined
  first; a page left without elements is deleted. A page that changes gets
  a new version and loses its snapshot, so no image of their elements stays
  in a preview, and a file of theirs that a page still names (another
  member's element, the backdrop) is taken out of the page. Their presence
  goes with them. The links they made stay: they are the collection's.
- **Account deletion.** `DELETE /me` marks the account, and within the hour
  the purge does the same in every collection, in that account's own
  transaction and before its row is deleted. Each collection it owns
  passes to the editor who joined first, or is deleted with its files when
  no editor is left, viewers or not. The links it made are revoked; its
  profile, memberships, presence and blocks (both ways) are deleted; reports
  keep their rows with its ids set to null. Signing in again with the same
  Apple ID does this at once.
- **Files** have their keys queued in `shared_asset_deletions`, as a page or
  collection delete does, and the hourly pass deletes them in R2, retried
  until R2 confirms (Sharing API, the hourly sweep). Files no page has used
  for 7 days and uploads never saved in a page after 24 hours go the same
  way.
- **The change feed** (`shared_changes`, ids only) is pruned in the same
  hourly pass after 30 days, except each live page's latest change, which
  gives the page its `seq` (api #176, Sharing API, Sync). Expired
  `shared_presence` rows go too. Every page, membership and collection
  change above writes a change row, so other members' phones see it at
  their next sync; a deleted collection reads as `deleted`.

The policy can state these rows once the service with them is deployed.

## Taste events

Tier 2 (design 4.2): which catalog items the user was shown and what they
did with them. Choices only, never content: no text, images, prompts or
mood. `taste.py`.

| route | body | answer |
|---|---|---|
| `POST /events` | `Authorization: Bearer <access>`, `{"event_version": 1, "events": [...]}` | `{"stored", "duplicates"}`; 401; 403 switch off; 404 collection off; 422 bad batch; 429 over the daily cap |
| `GET /me/preferences` | `Authorization: Bearer <access>` | `{"taste_events_enabled"}` |
| `PUT /me/preferences` | `Authorization: Bearer <access>`, `{"taste_events_enabled": bool}` | the same; `false` deletes the user's events |

- **Off by default.** `/events` answers 404 unless
  `TASTE_EVENTS_ENABLED=1` (`.env`), read at startup. Turn it on only once
  the privacy policy and the App Privacy label (Usage Data > Product
  Interaction, linked, Analytics) say so. The preferences routes answer
  either way, so a user can always turn the switch off.
- **The switch** is "Use my choices to improve and personalize
  MiraNote" (`users.taste_events_enabled`, on by default). Off: the user's
  events are deleted in the same request and `/events` answers 403 until
  it is on again. A batch in flight is either stored before the switch
  goes off (and deleted with the rest) or refused. Signed out: nothing is
  collected (`/events` needs an access token); the app drops the events.
- **A batch** is 1 to 100 events. One bad event refuses the whole batch
  with 422 and nothing is stored; the app drops a batch answered 403, 404
  or 422, refreshes its token and resends on 401, and resends one that
  failed otherwise. An `event_id` already stored is
  skipped (`duplicates`), so resending is safe.
- **The daily cap** (api #123, `taste.TASTE_EVENTS_DAILY_CAP`) is 5,000
  events per user per rolling 24 h, by server receipt time
  (`received_at`), not the client's `occurred_at`. A batch that arrives
  once the user is already at the cap answers 429
  `{"reason": "quota", "feature": "taste_events", "limit", "resets_at"}`
  instead of storing anything, whole, same as a bad event; a batch that
  starts under the cap and would cross it is still stored (the cap is
  checked once per call, not per event). Picked against the server-side
  batch contract (1-100 events per call, one event per picker pick)
  rather than real iOS traffic: the iOS side (api #95 step 8) logs no
  taste events yet.
- **No free text.** A field outside the list below is refused.
  `surface` and `item_id` are catalog ids: `[a-z0-9][a-z0-9_.-]{0,63}`,
  lowercase and without spaces. That is a format check, not the catalog:
  it refuses typed text (spaces, capitals, punctuation, non-ASCII), but a
  slug such as `my-dog-died` fits, so the app sends only ids from its own
  catalog, never one built from what the user wrote. Writing tone is the
  tone option the user picked (`tone_choice`), never inferred from their
  writing.
- **`event_version`** is one global version of this format, raised with
  the app release that changes it; the server accepts only `1`.
- No server-side style profile in 1.0: the app ranks on device, and the
  server only aggregates across users.

Every event:

| field | type | |
|---|---|---|
| `event_id` | uuid | client-generated, the idempotency key |
| `session_id` | uuid | the app's session, client-generated |
| `occurred_at` | ISO 8601 with offset | at most 1 day ahead of the server |
| `app_version` | `1.0.2` | up to 4 numeric parts |
| `build` | `42` | up to 4 numeric parts |
| `tz_offset_minutes` | int, -720..840 | the device's offset from UTC |
| `name` | registered name | below |
| `surface` | catalog id | where it was shown, e.g. `font_picker`, `sticker_tray` |
| `item_type` | the name's item type | below |
| `item_id` | catalog id | e.g. `serif-02` |
| `position` | int 0..999, optional | rank shown |
| `action` | `shown`, `selected`, `kept`, `undone`, `deleted`, `regenerated` | log `shown` too: it is the denominator |
| `request_id` | uuid, optional | the `ai_usage` request, when the item came from AI |

Registered names (`taste.EVENTS`); adding one is a line there and a row
here:

| `name` | `item_type` | what |
|---|---|---|
| `layout_choice` | `layout` | a page layout |
| `font_choice` | `font` | a font |
| `color_choice` | `color` | a color or palette |
| `sticker_style_choice` | `sticker_style` | a sticker style |
| `tone_choice` | `tone` | a writing tone option |
| `image_style_choice` | `image_style` | the style of an AI image |

## Usage API (quotas)

| route | caller | body | answer |
|---|---|---|---|
| `POST /usage/reserve` | AI services | `{"user_id", "feature", "request_id", "units"?, "model"?, "cost_usd"?}` | 200; 401 `unknown_user`; 409 `duplicate_request` / `request_id_conflict`; 429 `quota`; 503 `service_paused` |
| `POST /usage/reserve_beta` | AI services, for the shared beta token or the internal tooling token | `{"feature", "request_id", "units"?, "model"?, "cost_usd"?, "account"?: "beta" \| "tooling"}` | 200 `{"request_id", "plan": "beta" \| "tooling"}`; 409 `duplicate_request` / `request_id_conflict`; 429 `quota` (the route's daily cap for that account); 503 `service_paused` |
| `POST /usage/settle` | AI services | `{"request_id", "status": "ok" \| "failed", "cost_usd"}` | `{"status"}`; 404 `unknown_request` |
| `POST /usage/user` | AI services, on every signed-in call that does not reserve | `{"user_id"}` | `{"user_id"}`; 401 `unknown_user` (deleted or never existed) |
| `GET /me/usage` | app, `Authorization: Bearer <access>` | | `{"plan", "environment", "features": {feature: {"limit", "used", "remaining", "window", "resets_at"}}}` |

- Entitlement: Plus while the user owns an unrevoked subscription whose
  `expires_at` or `grace_period_expires_at` is in the future (the
  timestamps, not `status`, decide). A Production chain wins over a
  Sandbox one; a Sandbox entitlement has its own lower caps.
- Caps are all in `quotas.py` (`CAPS`); change a number and restart.
  Features: `chat`, `expand` (expand, polish, rewrite, clean, shorten,
  keywords and caption), `image_generate`, `image_edit` (stylize, AI
  border), `photo_push`, `mood` (signed-in only), `describe` (describe
  and prompt-based cutout), `collections_round` (the three photo
  collection rounds), `transcribe` (hosted-YanYi transcription only).
  Windows: rolling 24 h, rolling 7 days, or the UTC month.
- Reserve locks the user's row (`SELECT ... FOR UPDATE`), counts the window
  and inserts a `pending` row in one transaction, so parallel requests
  cannot overshoot a cap. `ok` rows count, `failed` rows do not, and a
  `pending` row counts for 10 minutes (`PENDING_COUNTS_FOR`): long enough
  for the longest call (the 300 s compose cap), so a call that never
  settles stops holding its unit. A retried `request_id` runs again only
  if its row failed.
- A 429 body: `{"reason": "quota", "feature", "plan", "limit",
  "resets_at"}`; `resets_at` is when the next unit frees up.

### Daily cost budgets (kill switch)

Design 6.3, in `budget.py`. Reserve sums today's (UTC) `cost_usd` of the
`ok` and `pending` rows (a pending row at the estimate the AI service
sent with reserve, `ai_auth.COST_USD`, until settle sets the real cost);
once a budget is reached, that feature answers
503 for everyone until the next UTC midnight or a raised budget (restart):

```json
{"reason": "service_paused", "feature": "chat", "resets_at": "2026-11-18T00:00:00+00:00", "detail": "..."}
```

The AI services pass it to the app as is. All budgets are off by default
(unset or empty = no budget); set them in `poc/accounts/.env` (not the
repo root `.env`, which this service does not read), in USD:

| variable | budget |
|---|---|
| `ACCOUNTS_DAILY_BUDGET_USD` | all features together |
| `ACCOUNTS_DAILY_BUDGET_USD_CHAT`, `_EXPAND`, `_IMAGE_GENERATE`, `_IMAGE_EDIT`, `_PHOTO_PUSH`, `_MOOD`, `_DESCRIBE`, `_COLLECTIONS_ROUND`, `_TRANSCRIBE` | one feature |

`0` pauses a feature at once. A malformed value or an unknown name
stops the service at startup, and the `daily budgets` line logged at
startup lists the budgets in force. The first refused call of the day logs
`daily budget reached` (scope, budget, spend) once per process.
`.venv/bin/python budget.py` prints today's spend per feature next to the
budgets.

Gaps: reserves of different users at the same moment can each see the
spend before the others' rows commit (the lock is per user), so a budget
can be overshot by those calls: at most one per database connection (15
with SQLAlchemy's default pool). While the AI services run with
`METER_BETA_TOKENS=1`, the shared beta token reserves too
(`/usage/reserve_beta`, below), with rows tagged `device_key_id='beta'`
instead of a `user_id`, so its spend counts here the same as anyone
else's (api #41). Off (the default), beta calls never reach this service:
they are neither counted nor paused, and only beta_auth's rate limit bounds
them.

### Beta daily caps

Api #41, in `budget.py`. Only in force while the AI services run with
`METER_BETA_TOKENS=1` (repo root `.env`; off by default, see step 6 of the
deploy below). The shared beta token has no per-caller identity
(every TestFlight build carries the same token), so instead of a plan's
rolling cap it gets one flat daily request cap per route, shared by every
beta caller together. `/usage/reserve_beta` answers 429 over the cap, in
the same shape a user quota does:

```json
{"reason": "quota", "feature": "chat", "plan": "beta", "limit": 500, "resets_at": "2026-11-18T00:00:00+00:00"}
```

Set per feature in `poc/accounts/.env`, as a whole number of requests/day;
unset keeps the default in `budget.py` (`_DEFAULT_BETA_CAPS`, generous
until tuned from real beta spend):

| variable | caps |
|---|---|
| `BETA_DAILY_CAP_CHAT`, `_EXPAND`, `_IMAGE_GENERATE`, `_IMAGE_EDIT`, `_PHOTO_PUSH`, `_MOOD`, `_DESCRIBE`, `_COLLECTIONS_ROUND`, `_TRANSCRIBE` | one feature's daily request cap |

A malformed value stops the service at startup, and the `beta daily caps`
line logged at startup lists the caps in force. Counted the same way as a
user cap: `ok` rows and `pending` rows younger than `PENDING_COUNTS_FOR`,
for today (UTC); resets at the next UTC midnight. This cap is independent
of the USD kill switch above -- a route can be beta-capped, cost-budgeted,
both, or neither.

### Tooling daily caps

Api #160, in `budget.py`. A second bearer token (`TOOLING_TOKENS` in the
repo root `.env`, next to `BETA_TOKENS`) for scripts and benchmarks that
call the deployed AI services directly: any script that calls
voice-to-text's `/transcribe` or another AI route over the network (the
2026-12-09 eval run sent about 2,750 `/transcribe` calls) must use it
instead of the shared beta token (api #160: a bulk run against the beta
token would exhaust its daily cap for every tester, and pollute tester
usage metrics). Such a script reads its token from an environment variable
(`MIRANOTE_TOOLING_TOKEN` by convention) and fails loudly if it is unset;
it must never fall back to a beta token. A value also in `BETA_TOKENS` is
served as a beta token, and startup warns.

The stt-funasr benchmarks (`poc/stt-funasr/bench.py`, `ctx_eval.py`) are
not such scripts: they call an stt-funasr instance's own `/transcribe`
with its `STT_FUNASR_TOKEN`, which this gate never sees, and they read
fields voice-to-text does not answer.

Metered under the same `METER_BETA_TOKENS` switch as the beta token: off
(the default), a tooling call goes straight to the handler like a beta
call does -- no accounts service needed, since many hosts (beta included,
as of api #160) do not have one running yet. On, it reserves and settles
on a metered route through the same `/usage/reserve_beta` call as the beta
token but with `"account": "tooling"`. Its rows are tagged
`device_key_id='tooling'` (instead of `'beta'`), so once metering is on
they are counted and capped separately from the beta pool and excluded
from tester metrics by filtering that column.

Set per feature in `poc/accounts/.env`, as a whole number of requests/day;
unset keeps the default in `budget.py` (`_DEFAULT_TOOLING_CAPS`):

| variable | caps |
|---|---|
| `TOOLING_DAILY_CAP_CHAT`, `_EXPAND`, `_IMAGE_GENERATE`, `_IMAGE_EDIT`, `_PHOTO_PUSH`, `_MOOD`, `_DESCRIBE`, `_COLLECTIONS_ROUND`, `_TRANSCRIBE` | one feature's daily request cap |

A malformed value stops the service at startup, and the `tooling daily
caps` line logged at startup lists the caps in force.

### Internal routes stay off the tunnel

`/usage/reserve`, `/usage/settle` and `/usage/user` take `X-Internal-Secret`
(`ACCOUNTS_INTERNAL_SECRET`, the same value in the repo root `.env` for the
AI services). The AI services call them on `127.0.0.1:8007`, never through
the tunnel. The tunnel must not serve them: put this rule **above** the
`beta-accounts` hostname rule (step 3 of the deploy below):

```yaml
  - hostname: beta-accounts.miranote.app
    path: ^/usage/
    service: http_status:404
```

As a second fence, a request carrying cloudflared's `Cf-Connecting-IP`
header is answered 404 by the service itself, secret or not.

## Subscriptions API

| route | caller | body | answer |
|---|---|---|---|
| `POST /subscriptions/sync` | app, `Authorization: Bearer <access>` | `{"signed_transaction", "signed_renewal_info"}` | `{"plan", "environment", "status", "expires_at"}`; 400 invalid signed data; 403 / 409 another account's purchase; 429 relinked too recently or too many links today; 503 not configured |
| `POST /appstore/notifications` | Apple | `{"signedPayload"}` | 200; 400 invalid signed data; 503 not configured (Apple retries) |

- The app sends one chain per call: the `jwsRepresentation` of the
  transaction and of the renewal info from `Product.SubscriptionInfo.Status`,
  after a purchase, on launch when signed in, and on Restore.
- Everything Apple signs is verified with Apple's `app-store-server-library`
  (chain to Apple's root certificate, Apple's OIDs, our bundle id, and the
  app's Apple ID on Production notifications). Production and Sandbox are
  both accepted and tagged on the row; Xcode / local StoreKit data is not.
- The row is recomputed from the snapshot every time (design 5.1); one
  whose transaction or renewal info was signed earlier than the row's
  `last_signed_date` is not applied.
- Ownership (design 5.3): a chain whose `appAccountToken` is the caller is
  the caller's; one naming another live account is refused (403). With no
  token, or a deleted account's, an unowned chain is linked to the caller
  (at most once per chain per 30 days, at most 3 links per user per day)
  and Apple's Set App Account Token is called; a chain owned by someone
  else is refused (409). Every link is logged with its source.
- Notifications (design 5.4) are stored once by `notificationUUID` and
  applied in the same transaction, without `appAccountToken`. A
  notification links only an unowned chain, only to a live account.
  `CONSUMPTION_REQUEST` and `TEST` are stored, not applied. A refund
  removes Plus; used quota stays used.

Apple's root certificate is committed: `AppleRootCA-G3.cer` from
<https://www.apple.com/certificateauthority/>, as PEM in
`certs/AppleRootCA-G3.pem` (the repo's text checks refuse binary files).
At startup the SHA-256 of its DER form is checked against the pin in
`config.py`; on a mismatch, or when the file cannot be read, the error is
logged and both routes answer 503 (the rest of the service runs). No
setting replaces this root, so nothing but Apple's can vouch for a
purchase.

Settings (`.env`, all optional; without `APPSTORE_APP_APPLE_ID` both
routes answer 503 and the rest of the service runs):

| setting | what |
|---|---|
| `APPSTORE_APP_APPLE_ID` | the app's numeric Apple ID (App Store Connect, App Information) |
| `APPSTORE_KEY_PATH`, `APPSTORE_KEY_ID`, `APPSTORE_ISSUER_ID` | the In-App Purchase key (.p8) and its ids (App Store Connect, Users and Access, Integrations). For Set App Account Token and `backfill.py`; without it a sync still links, Apple keeps the old token |

In App Store Connect, set both the Production and the Sandbox Server
Notifications URL (version 2) to
`https://beta-accounts.miranote.app/appstore/notifications`.

### Backfill

No scheduled job in 1.0. After downtime, or when a row looks wrong,
recompute rows from Apple's Get All Subscription Statuses:

```bash
.venv/bin/python backfill.py
.venv/bin/python backfill.py 2000000123456789
```

With no ids it walks every chain in `subscriptions`; an id not in the table
is looked up in Production, or Sandbox with `--sandbox`. A chain that
fails is skipped and listed at the end, and the command exits 1; rerun it
with those ids.

## Sharing API

Shared collections (collaboration v0, api #174): `sharing.py`, design
sections 1.1-1.3, 3, 6.2 routes 1-4 and 6-12, 6.3 and 6.5 of the
[collaboration design](https://github.com/MiraNote-AI/.github/issues/40#issuecomment-7521404752).
Pages and files (api #175): `sharing_pages.py` and `storage.py`, design 2,
4.1-4.3, 6.2 routes 13-18, 6.3-6.5. What leaves with a person who leaves,
is removed or deletes their account (api #177): `sharing_purge.py`, design
1.7 and 9.1-9.2 (Data retention above). Sync (api #176): `sharing_sync.py`,
design 5.1, 5.3, 2.3, 6.2 route 5 and 6.5. Reports, blocks, suspension and
the moderation tools (api #178): `sharing_safety.py`, `sharing_webhook.py`
and `sharing_admin.py`, design 11, 6.2 routes 19-20 and 9.4, decision Q15.

**Order (from the review of #173).** `shared_collections.owner_id`,
`shared_pages.author_id` and `shared_assets.uploader_id` have no cascade,
so an account that owns a collection or wrote a shared page or file can be
deleted only once #177's purge step has passed the collection on and
deleted the pages and files. Without it, such an account stopped the purge
and retention step of every hourly pass and could not sign in again. That
step is in this code since api #177, so the gate for deploying the sharing
routes to a live accounts service is met once #177 is merged and deployed
with them.

| # | route | auth | body | answer |
|---|---|---|---|---|
| 1 | `GET /shared/profile` | user | | `{"display_name": "Ann" \| null}` |
| 2 | `PUT /shared/profile` | user | `{"display_name"}` | `{"display_name"}`; 422 `invalid_name` |
| 3 | `PUT /shared/collections/{id}` | user | `{"title"}` | 201 created (the caller is owner) / 200 renamed (owner): the collection; 409 `collection_limit`; 422 `invalid_title` |
| 4 | `DELETE /shared/collections/{id}` | owner | | 204; the files' R2 keys are queued |
| 5 | `POST /shared/sync` | user | `{"cursors": {"<collection_id>": <seq>}}` | `{"collections": [...], "removed": [{"id", "why"}], "blocked_user_ids", "server_time"}` (Sync below); 422 `invalid_request`; 429 |
| 6 | `PATCH /shared/collections/{id}/members/{user_id}` | owner | `{"role": "editor" \| "viewer"}` | the member; 409 `owner_must_transfer` (own role), `collection_full`, `collection_limit`; 422 `invalid_role` |
| 7 | `DELETE /shared/collections/{id}/members/{user_id}` | self / owner | | 204: leave (self; the owner gets 409 `owner_must_transfer`) or remove (owner); the person's content leaves with them |
| 8 | `POST /shared/collections/{id}/owner` | owner | `{"user_id"}` | `{"collection_id", "owner_id", "role": "editor"}`; 409 `not_an_editor`, `collection_limit` |
| 9 | `POST /shared/collections/{id}/links` | owner, editor | `{"role", "reset": false}` | `{"link_id", "role", "url", "expires_at"}`; `reset` is owner only; 422 `invalid_role`; 429 |
| 10 | `DELETE /shared/collections/{id}/links/{link_id}` | owner | | 204, also when already revoked |
| 11 | `GET /shared/links/{token}` | public, optional | | `{"collection": {"title", "owner_name", "member_count", "page_count", "cover_url"}, "role", "expires_at", "member"}`; 404; 410; 429 |
| 12 | `POST /shared/links/{token}/join` | user | `{"display_name"?}` | `{"collection_id", "role"}`; 403 `cannot_join`; 409 `collection_full`, `collection_limit`, `profile_required`; 410; 429 |
| 13 | `PUT /shared/collections/{id}/pages/{page_id}` | owner, editor | `{"base_version", "mode", "doc", "snapshot_asset_id", "snapshot_stale"?}` | 201 (created) / 200: `{"version", "seq"}`; 409 `version_conflict` + `current_version`, `mode_mismatch`, `page_limit`; 413 `doc_too_large`; 422 `invalid_doc`, `asset_missing`, `author_mismatch`; 503 `storage_unavailable`; 429 |
| 14 | `GET /shared/collections/{id}/pages/{page_id}` | member | | the page: `{"id", "seq", "deleted": false, "mode", "author_id", "version", "doc", "snapshot_asset_id", "snapshot_stale", "title", "memory_date", "created_at", "updated_at", "updated_by"}` |
| 15 | `DELETE /shared/collections/{id}/pages/{page_id}` | author / creator, owner | | 204; the page's files are queued; 429 |
| 16 | `PUT /shared/collections/{id}/pages/{page_id}/presence` | member | `{"editing"}` | 204; 429 |
| 17 | `POST /shared/collections/{id}/assets` | owner, editor | `{"asset_id", "page_id", "kind", "content_type", "byte_size", "sha256"}` | 201 `{"upload": {"url", "method": "PUT", "headers", "expires_at"}}` / 200 `{"ready": true}`; 409 `asset_conflict`; 413 `too_large`; 422 `unsupported_type`; 429 `quota_exceeded` + `used`, `limit`; 503 |
| 18 | `POST /shared/collections/{id}/assets/urls` | member | `{"asset_ids"}` (at most 100) | `{"urls": {"<asset_id>": "<url>"}, "expires_at"}`; 503 |
| 19 | `POST /shared/reports` | member, or a working link | `{"collection_id", "page_id"?, "user_id"?, "reason", "note"?, "link_token"?}`; `collection_id` may be left out when `link_token` is sent | 202 `{"report_id"}`; 422 `invalid_reason`, `invalid_note`, `invalid_request`; 403 `not_member`; 404; 429 |
| 20 | `PUT /shared/blocks/{user_id}` | user | | 204; also removes them from the caller's collections; 404; 422 `invalid_request` (oneself) |
| 20 | `DELETE /shared/blocks/{user_id}` | user | | 204, also when there was no block |
| 20 | `GET /shared/blocks` | user | | `{"blocks": [{"user_id", "display_name"}]}`, newest first |

A collection is `{"id", "title", "owner_id", "seq", "created_at",
"updated_at"}`; a member is `{"user_id", "role", "display_name",
"joined_at"}`.

- **Errors** are `{"reason", "detail"}`, with any extra field flat beside
  them (`current_version`; `used` and `limit`). 404 `not_found` for an id
  the caller cannot see (an unknown collection, or a member, link or page
  not in it). 403 `not_member` when the caller is not, or no longer, in the
  collection. 403 `forbidden_role` when their role does not allow it. 403
  `suspended` for a suspended user's write (Suspension below). A body or
  id that does not parse is 422 `invalid_request`. 401 comes from
  `current_user`, as on every accounts route.
- **Rights** (design 3, Q5) are one table in code, `sharing.RIGHTS`. The
  owner renames, deletes, changes roles, removes, transfers, and resets or
  revokes links. Owner and editors get the existing links. Editors and
  viewers leave; the owner first names an editor as the new owner (route
  8), who becomes owner while the old owner becomes an editor.
- **Members.** At most 10 per collection, the owner included (Q13). A
  removed member keeps a row with role `removed`: an old link answers 403
  `cannot_join`. The owner's `PATCH` back to a role brings them back in;
  the owner's `DELETE` of that row lets them join again. Leaving deletes
  the row, so a member who left can join again. Leave and remove also take
  the person's content out of the collection, in the same transaction
  (Data retention above). The owner cannot leave, so when the last editor
  or viewer leaves, the owner stays on alone and nothing else happens. When
  the owner's account is deleted with no editor left, the collection is
  deleted, even if viewers remain (Q4 A, design 9.2).
- **Join.** A member already in gets their own role back, whatever the
  link. Otherwise the link must work (410), the owner must not have
  removed or blocked the caller (403 `cannot_join`), the collection must
  have room (409 `collection_full`) and the caller fewer than 100 joined
  collections (409 `collection_limit`). A caller without a display name
  sends `display_name`, or gets 409 `profile_required`.
- **Links.** At most one live link per role, made when first asked for,
  valid 14 days (Q14). The URL is `https://share.miranote.app/s/<token>`,
  the token `base64url(link_id || HMAC-SHA256(SHARE_LINK_KEY,
  link_id)[:16])` (43 characters), compared in constant time. Nothing
  secret is stored; changing `SHARE_LINK_KEY` kills every link. An unknown
  or altered token is 404 `not_found`; a link that no longer works is 410
  `link_expired`, `link_revoked` or `collection_deleted`. Both bodies say
  nothing about the collection. The request log writes the path as
  `/shared/links/{token}`.
- **The preview** (route 11) needs no token; with a valid one, `member`
  says whether the caller is in the collection (an invalid one counts as
  none). `cover_url` is a 1 h GET URL of the snapshot of the cover page
  (`cover_page_id`), or of the newest page that has a snapshot when no
  cover is set; `null` without one, or without storage.
- **Deleting a collection** queues `c/<collection_id>/<asset_id>` of each
  of its files in `shared_asset_deletions`, in the same transaction, then
  deletes it with its members, links, pages, files and changes. The hourly
  pass deletes the objects in R2 (Files below).
- **Change feed.** Every collection create, rename and ownership transfer
  writes a `collection` change, every membership change a `member` change
  (`ref_id` = the member's user id), and every page save or delete a
  `page` change (`ref_id` = the page id), into `shared_changes`. Each
  takes the next `seq` with `UPDATE shared_collections SET seq = seq + 1`
  in the same transaction (design 4.1). A request that changes nothing
  writes nothing. Links are not in the feed. A new display name (route 2)
  writes a `member` change in each collection where the user is owner,
  editor or viewer, so the other members' next sync brings it (api #176).
  The hourly pass deletes changes older than 30 days, except the last
  change of each page that still exists (Sync below).
- **Sync** (route 5, `sharing_sync.py`, api #176; design 5.1, 2.3). The
  phone sends the `seq` of its last answer for each collection it has, and
  gets, for every collection where it is owner, editor or viewer:
  `{"id", "title", "owner_id", "cover_page_id", "role", "seq", "members",
  "pages", "has_more", "resync", "page_ids", "editing"}`.
  - `seq` is the next cursor: the collection's last change, or with
    `has_more` the `seq` of the last page in this answer.
  - `pages`: each page written or deleted after the cursor, once, in `seq`
    order, at most 200: a page as route 14 answers it, with the `seq` of the
    change that last wrote it, or `{"id", "seq", "deleted": true}`.
  - `members`, each `{"user_id", "display_name", "role", "joined_at"}`
    (owner, editor, viewer; `removed` rows are not listed), when a
    `member` change is after the cursor, on cursor 0 and on a resync;
    otherwise `null`.
  - A collection the phone sends no cursor for (just joined) is answered
    from 0, in full. A cursor the server has not reached is answered as a
    resync from 0.
  - `resync: true` with `page_ids` (every page of the collection) when a
    change after the cursor was pruned. The phone drops the pages not
    listed; `pages` still holds only the live pages written after the
    cursor, 200 at a time, and the continuation moves on. The prune keeps
    the last change of every page that exists, so each page keeps its
    `seq` (route 14's too) and a resync always knows which pages to send.
  - `editing`: `{"page_id", "user_id", "until"}` for each presence row still
    running, of a member still in.
  - The docs of one answer stay under 8 MB (`ANSWER_BYTES`): past it, a
    collection says `has_more` with what fit, maybe nothing (its `seq` is
    then the cursor sent). The first page of an answer always goes.

  `removed` answers each cursor of a collection the caller is no longer in:
  `deleted` when the collection is gone (its feed went with it; also an id
  the server never had), `removed` when the caller's row has the role
  `removed`, `left` when there is no row (they left, or the owner let a
  removed member back in by deleting the row). The app shows a notice for
  `removed` and `deleted`, not for `left` (design 5.3).
  `blocked_user_ids` are the users the caller blocked; their pages still
  come (design 11). `server_time` is UTC with milliseconds, like
  `editing.until` and `members.joined_at`. Cursor keys are uuids in either case, values 0 to
  2^63 - 1, at most 500 keys (else 422 `invalid_request`). The answer is
  read in one `REPEATABLE READ, READ ONLY` transaction, so a page and its
  `seq` agree.
- **Concurrency.** Every write locks the collection's row first, then
  checks the caller's role, then writes. So two joins near the limit, a
  join and a reset of its link, and two owner actions at once run one
  after the other (`tests/test_sharing.py`, "concurrency").
- **Limits** (design 6.5). Counted in the database: 50 owned and 100
  joined (editor or viewer) collections per user, 409 `collection_limit`;
  10 members, 409 `collection_full`; 1,000 pages, 409 `page_limit`.
  Rate limits, 429 `rate_limited` with `Retry-After` (seconds): 300 calls
  a minute per user across every `/shared/*` route but the preview, sync
  included (counted before the body is read, so refused calls count too;
  `sharing.count_call`, api #176), 30 joins
  an hour, 20 link resets and 20 reports a day per user (only reports that
  pass the checks count), 60 previews a minute per IP,
  60 writes a minute per user (routes 13, 15 and 16 together; file
  registrations are not counted, since the per-file sizes and the quota
  bound them, so a page with 20 files is one write). Rate limits live in
  each process's memory, so each machine counts its own (A5).
- **Pages** (routes 13-16). The doc is the app's `Memory` JSON with
  `format` 1 and an `authors` map (design 4.2), stored as given; the
  layout is not looked at. A save runs in one transaction under the
  collection's lock:
  - `base_version` 0 creates the page; otherwise it must equal the
    page's version, or 409 `version_conflict` with `current_version`.
    A save with `base_version` > 0 of a page that is not there is 404 (it
    was deleted). A page keeps its `mode` (409 `mode_mismatch`).
  - An `own` page is saved only by its author, a page made `together` by
    any owner or editor; a viewer, even the author, cannot (403
    `forbidden_role`).
  - The doc: at most 256,000 bytes as compact UTF-8 JSON (413
    `doc_too_large`; the request itself at most 1,000,000) and 200
    elements; `format` 1; no `isDraft`, `hasBeenSaved` or `savedAt`;
    `memory.title` a string and `memory.memoryDate` an ISO 8601 time with
    a zone; element ids unique uuids; item kinds `text`, `image`,
    `sticker`, `sound`; file names `<asset_id>.<ext>` or empty; no NUL
    and no NaN (422 `invalid_doc`). Uuids are read in either case.
  - `authors` names every element and no other. On an `own` page each is
    the page's author; on a page made together, an element the stored
    version has keeps its author there and a new one is the saver's (422
    `author_mismatch`).
  - Every file the doc and `snapshot_asset_id` name must be a file of
    this collection that no other page uses, and the snapshot a
    `snapshot` file (422 `asset_missing`). One still pending is HEADed in
    R2 and must have its registered size; it is then ready and the
    page's. The page's files it no longer names get `unreferenced_since`,
    and the mark is cleared on ones named again.
  - `title` and `memory_date` are copied from `memory.title` and
    `memory.memoryDate`; `version` + 1; one `page` change.

  Delete is the author's (an `own` page) or the creator's (together),
  while they are an owner or editor, or the owner's for any page: it
  queues the keys of the page's files and deletes their rows. Presence
  `{"editing": true}` (anyone who may edit the page) holds the caller's
  row 45 s; `false` deletes it.
- **Files** (routes 17-18, `storage.py`). The phone registers each file,
  then PUTs it straight to R2 with the URL, sending exactly the returned
  headers; the service never carries file bytes.
  - Kinds and types: `photo`, `sticker`, `backdrop` as `image/jpeg` or
    `image/png` (8 MB), `audio` as `audio/mp4` (20 MB), `snapshot` as
    `image/jpeg` (12 MB); otherwise 422 `unsupported_type` or 413
    `too_large`. Sizes are decimal: MB = 1,000,000 bytes.
  - Quota: 1 GB (1,000,000,000 bytes) per uploader across collections,
    pending files counted: 429 `quota_exceeded` with `used` and `limit`,
    no `Retry-After`.
  - The PUT URL lasts 15 minutes and signs the content type and length.
    A file already ready answers 200 `{"ready": true}`; registering a
    pending one again (its uploader) gives a new URL and a new 24 hours.
    An id used in another collection, or pending for another uploader, is
    409 `asset_conflict`.
  - Route 18 signs 1 h GET URLs for ready files of the collection; other
    ids are left out. Signing is local: neither route calls R2.
  - The object key is `c/<collection_id>/<asset_id>`. A file belongs to
    the page it was registered for, or to the first page that saves it.
  - Without the four `R2_*` settings, routes 17 and 18, and a save that
    must HEAD a pending file, answer 503 `storage_unavailable`; so does a
    save when R2 does not answer. Everything else runs.
  - `boto3` 1.42.97, the last release for Python 3.9: presigning is local
    and the two network calls (HEAD, DeleteObjects) run in a thread.
- **The hourly sweep** (`purge.py`, design 6.4), after the purge and
  retention: files unreferenced for 7 days and registrations pending for
  24 hours have their keys queued and their rows deleted. Then the queue
  goes to R2 by `DeleteObjects`, 1,000 keys at a time, each key once per
  pass; a key leaves the queue only when R2 confirms it. When R2 refuses
  `DeleteObjects` itself with a client error that is not about the
  credentials (such as `NotImplemented`, `InvalidRequest` or `BadDigest`,
  or any 400 or 501: R2 may refuse the CRC32 body checksum botocore 1.42
  sends), that batch goes one `DeleteObject` per key instead, which has no
  body; a key leaves the queue once its delete answers 204 or 404, and one
  log line gives the error code. When R2 fails otherwise (credentials,
  throttling, 5xx, the network) or is not configured, the queue waits for
  the next pass and nothing else fails. A batch's queue rows stay locked until R2 answers, so a new
  registration of one of those files (which takes its key out of the
  queue) waits, and its upload is not deleted. An object PUT after its
  collection or page was deleted has no row: the bucket's lifecycle rule
  (api #180) is the backstop.
- **The feed prune** (`purge.prune_shared_feed`, api #176), last in the
  hourly pass, in its own transaction: `shared_changes` rows older than 30
  days, except the last change of each page that still exists, and
  `shared_presence` rows whose `until` has passed. The hourly pass runs
  four steps, each on its own: the purge (`purge.purge_accounts`, one
  transaction per account), the retention deletes (`purge.delete_expired`),
  the file sweep and the feed prune, and a fifth since api #178, the
  report posts that failed (Reports below). A failure of one is logged and
  does not stop the others; `purge.py` as a CLI runs all five.
- **Client IP** (`sharing.client_ip`). The preview's per-IP limit counts
  `CF-Connecting-IP` when the connection comes from loopback (127.0.0.1
  or ::1) and the header holds one address. The beta's cloudflared runs
  on the same Mac, connects from loopback and passes on that header,
  which Cloudflare sets to the visitor's address. From any other peer the
  header is ignored and the peer counts, since anyone can send it; a
  loopback request without it counts as the peer too.
  - Anything else on the Mac also connects from loopback, so it is
    trusted like cloudflared.
  - uvicorn's proxy headers come first. They are on by default and trust
    127.0.0.1, so a loopback request with `X-Forwarded-For` reaches the
    service with that header's last entry other than 127.0.0.1 as its
    peer, and counts as that address.
  - An IPv6 visitor counts per address, not per /64.
  - If the service moves to Fly, its proxy is not on loopback, and every
    preview would count as the proxy: read `Fly-Client-IP` then, from
    Fly's proxy only. Design 6.5 also suggests a Cloudflare
    rate-limiting rule on `share.miranote.app`.
- **Reports** (route 19, `sharing_safety.py`, api #178; design 11, App
  Review 1.2). The reporter is an owner, editor or viewer of the
  collection, or sends a working link of it as `link_token` (the token of
  route 11, for the report on the join sheet); anyone else gets 403
  `not_member`. With `link_token`, `collection_id` may be left out (api
  #188: route 11 does not give the id): the report is then the link's
  collection's, and a token that does not work (bad, revoked, expired, or
  its collection deleted) gets that same 403 `not_member`. With both, the
  link must be of that collection. With neither, 422 `invalid_request`
  (after the reason and note checks). `reason` is one of `spam`,
  `sexual`, `harassment`, `violence`, `self_harm`, `other` (else 422
  `invalid_reason`). `note` is optional, trimmed, at most 500
  characters, and may hold line breaks and tabs but no other control
  character (422 `invalid_note`). `page_id` must
  be a page of the collection and `user_id` an account (404). The report
  is stored with status `open`, then the answer is 202 `{"report_id"}`.
  20 reports a day per user (429 `rate_limited` with `Retry-After`).
- **The moderation webhook** (`sharing_webhook.py`, decision Q15). After
  the report's transaction commits, it is posted to
  `SHARING_REPORT_WEBHOOK_URL`, a private Discord channel, as plain text:
  the report id, the reason, the collection id, the page id (or `none`),
  `note: yes` or `no`, and the command that shows it. Nothing else: no
  note text, no name, no title, no image, no file URL. Mentions are off.
  `posted_at` records the post. A post that fails (an answer other than
  2xx, such as a 429, a timeout, or no connection) leaves `posted_at`
  null; the hourly pass posts those reports again, oldest first, at most
  100, stopping at the first failure. Each post holds the report's row
  lock and another post skips a locked row, so the route and the pass do
  not post one report twice at once; a post Discord took whose
  `posted_at` did not commit is posted again. The report is in the
  database before anything is sent, so a failed post never loses it.
  Without the setting, nothing is posted, and the hourly pass logs how
  many reports wait; once it is set, the waiting reports are posted. The
  team answers in the channel within 24 h in the beta (Q15) and acts with
  the moderation commands below.
- **Blocks** (route 20). A block is the blocker's own. Sync sends the
  blocked ids as `blocked_user_ids` and the phone hides their pages and
  elements (api #176). The server refuses their join to a collection the
  blocker owns (403 `cannot_join`), and on `PUT` removes them from every
  collection the blocker owns where they are editor or viewer, as the
  owner's remove does: role `removed`, a `member` change, their content
  leaves with them (route 7). Every collection the blocker owns is locked
  first, in id order, so a join at the same time either comes first and
  is then removed, or waits and sees the block. Unblocking does not let
  them back in: the owner can (route 6 or 7). Blocking oneself is 422
  `invalid_request`, an id with no account 404.
- **Suspension** (`sharing.writer`, api #178). A user with
  `shared_profiles.suspended_at` set (`sharing_admin suspend-user`) gets
  403 `suspended` on every route that adds or changes content, names or
  membership: profile (2), create and rename (3), role change (6), links
  (9), join (12), page save (13), presence (16) and file registration
  (17). The check comes after the call limit and before anything else.
  Reads, sync, reports and blocks stay open, and so does what only takes
  something away: leave and remove (7), transfer (8, so an owner can hand
  the collection on and leave), revoke (10), page delete (15) and
  collection delete (4). A suspended user can still protect themselves and
  leave. A user who never chose a name gets a profile row with no name
  that only holds the suspension; others see no name for them, as before.

### Moderation commands

There is no admin UI in the beta (design 11). A team member runs these on
the accounts host, from `poc/accounts` with its `.env` (`DATABASE_URL`,
and the `R2_*` settings for the URLs), as `purge.py` and `backfill.py` are
run:

```bash
.venv/bin/python -m sharing_admin show-report <report_id>
.venv/bin/python -m sharing_admin show-link <link_id>
.venv/bin/python -m sharing_admin remove-page <page_id>
.venv/bin/python -m sharing_admin remove-user-content <user_id> [--collection <collection_id>]
.venv/bin/python -m sharing_admin suspend-user <user_id>
.venv/bin/python -m sharing_admin unsuspend-user <user_id>
.venv/bin/python -m sharing_admin close-report <report_id> actioned|dismissed
```

- **`show-report`** prints the report (status, reason, time, whether it
  was posted, the reporter, the note), the collection (title, owner), the
  reported user (name, role, suspension, their pages there) and the page
  (title, mode, author, version, each element's kind, author and text or
  file name), then each of the page's files with a presigned GET URL valid
  15 minutes. It downloads nothing and changes nothing. User text is
  printed quoted, with control and format characters as `\uXXXX`, so it
  cannot move the terminal.
- **`show-link`** prints an invite link (role, maker, expiry, revoked or
  not, joins), its collection (title, owner, members, cover) and every page
  of it (title, mode, author). A report from the share page arrives by
  email at `SHARE_SAFETY_EMAIL` with only the link id (Share page below);
  this finds the collection and its pages, to act on with the commands
  below. It changes nothing.
- **`remove-page`** deletes the page as route 15 does: its files are queued
  for deletion in R2, the cover is cleared if it was this page, and the
  members' phones drop it at their next sync.
- **`remove-user-content`** takes the user's pages, elements and files out
  of one collection (`--collection`) or of every collection, as leave and
  remove do (`sharing_purge.purge_user`). Their memberships stay: remove
  them as the owner, or suspend them.
- **`suspend-user`** / **`unsuspend-user`** set and clear `suspended_at`
  (Suspension above). A suspension is per account: a person who deletes
  their account and signs in again has a new one.
- **`close-report`** sets the status to `actioned` or `dismissed`, with
  the time (`handled_at`).

Each command runs in one transaction and prints what it found or changed.
Exit 0 when done, 1 when the id is not found (nothing changes), 2 for a
usage error, 3 when the command failed: then only the error's type is
printed, since a database error can quote row values. Nothing secret is
printed; the presigned URLs are the only credentials, and they expire
after 15 minutes. Reports are kept a year from when they were made, open
or closed (Data retention above).

## Share page

The web page behind a share link, the universal-link file and robots.txt
(api #179, WEB-1): `share_site.py` and its templates in `static/share/`,
design section 8, Q6 and Q8. Routes 21-23 of design 6.2:

| # | route | answer |
|---|---|---|
| 21 | `GET /s/{token}` | HTML: what was shared, read-only; 404 / 410 the one generic page; 429 |
| 22 | `GET /.well-known/apple-app-site-association` | `{"applinks": {"details": [{"appIDs": ["W7U365VR4U.ai.miranote.app"], "components": [{"/": "/s/*", "comment": "share links"}]}]}}`, `application/json`, no redirect |
| 23 | `GET /robots.txt` | `User-agent: *` / `Disallow: /` |

- **Host.** They answer only when the Host header names `SHARE_HOST`
  (`share.miranote.app` by default; any port, any case). On any other host
  they answer 404 `{"detail": "Not Found"}`, as an unknown route does, and
  count nothing. Every API route answers on every host as before, the
  share host included (Deploy below keeps the tunnel's share host to these
  three paths).
- **What the page shows** (design 8.1, Q6): the collection's title, "Ann
  invited you to add pages" (editor link) or "to view" (viewer link), the
  page and member counts, the cover, and the 6 newest pages (by when they
  were added), each as its snapshot with its title, date and "Added by
  Ann". Then "See all N pages in MiraNote", **Get MiraNote**
  (`SHARE_INSTALL_URL`), **Open in MiraNote** (`miranote://s/<token>`) and
  **Report this page** (`mailto:` `SHARE_SAFETY_EMAIL`, with the link id in
  the body so a report can be traced, with `sharing_admin show-link`,
  Moderation commands above; wrapped in `<!--email_off-->` so
  Cloudflare's email obfuscation leaves it alone).
- **What it does not show** (design 8.2): no member name but the owner's.
  A page the owner added says "Added by Ann"; anyone else's says "Added by
  a member", and a page made together says "Made together". No page text
  but titles, no user ids, no audio: a page's voice clips are an icon and
  a count ("1 voice clip -- listen in MiraNote"). A page whose snapshot is
  missing or not uploaded yet, or any page without storage, is a
  placeholder card. Without an owner name: "You're invited to add pages".
- **Images** are 1 h presigned GET URLs of the snapshots, signed locally
  (no call to R2); the cover is route 11's (`cover_page_id`, else the
  newest page with a snapshot). `og:title` is the title and `og:image` the
  cover, for rich previews in Messages. An unfurler that keeps the URL
  rather than the image loses the image after the hour.
- **Language:** English, or Simplified Chinese when `Accept-Language`
  ranks a `zh` tag (`zh`, `zh-CN`, `zh-TW`, ...) above every `en` tag; other
  languages do not count. The words are in `static/share/copy.html`.
- **One generic page** for a link that does not work: an unknown or
  altered token is 404, an expired, revoked or deleted link 410, with the
  same words ("This link no longer works") and nothing about the
  collection. The page reads the link and the collection on every
  request, so a reset is a 410 on the next one.
- **Headers on every HTML answer:** `X-Robots-Tag: noindex, nofollow,
  noarchive` (and the robots meta tag), `Cache-Control: no-store`,
  `Referrer-Policy: no-referrer` (R2 never sees the page URL),
  `Strict-Transport-Security: max-age=31536000`, and
  `Content-Security-Policy: default-src 'none'; img-src <the R2
  endpoint's origin>; style-src '<the stylesheet's sha256>'; base-uri
  'none'; form-action 'none'; frame-ancestors 'none'` (`img-src 'none'`
  without storage). Also `X-Content-Type-Options`, `X-Frame-Options`,
  `Permissions-Policy` and `Cross-Origin-Opener-Policy` as on the website,
  `Content-Language` and `Vary: Accept-Language`. No script, no external
  stylesheet or font; the CSS is inline (allowed by its hash) and the page
  is about 9 KB.
- **Limit and log.** Every page lookup counts against route 11's 60 a
  minute per IP (`sharing.client_ip`), together with the JSON previews;
  over it, a 429 page with `Retry-After`. The request log writes the path
  as `/s/{token}`.
- **Settings**, all optional (`.env.example`); a value that cannot be
  right stops the start, without quoting it:
  - `SHARE_HOST`, default `share.miranote.app`: a host name, no scheme or
    port.
  - `SHARE_INSTALL_URL`, default `https://miranote.app/`: where Get
    MiraNote leads, an `https://` URL. TestFlight's public link or the
    beta form in January, the App Store later.
  - `SHARE_SAFETY_EMAIL`, default `safety@miranote.app` (Q15).
  - `SHARE_APP_IDS`: the universal-link file's app ids, comma-separated
    `TEAMID.bundle.id`. Default: `APPLE_TEAM_ID`.`APPLE_BUNDLE_ID`, that is
    `W7U365VR4U.ai.miranote.app`. Before the app moves to another team,
    list both ids (design 8.5): Apple's CDN can take days to pick the file
    up.

## Keys

The kid is the RFC 7638 thumbprint of the public key, so there is nothing
else to configure. Make a key:

```bash
openssl ecparam -name prime256v1 -genkey -noout | openssl pkcs8 -topk8 -nocrypt
```

To rotate: put the new private key in `ACCOUNTS_SIGNING_KEY`, the old
key's public PEM (`openssl ec -pubout` on the old key) in
`ACCOUNTS_PREVIOUS_PUBLIC_KEY`, restart; after one hour (one access-token
lifetime) remove `ACCOUNTS_PREVIOUS_PUBLIC_KEY` and restart again.

## Migrations

From `poc/accounts`, against the database in `DATABASE_URL`:

```bash
.venv/bin/alembic upgrade head
.venv/bin/alembic current
```

Migrations are never run by the service itself. Try a new migration on a
Neon branch (for example `dev`) before running it on `production`.

## Run

```bash
poc/accounts/run.sh
```

Binds `127.0.0.1:8007` only (`ACCOUNTS_PORT` overrides the port), with
uvicorn's access log off. The service logs one JSON line per request to
stdout: method, path, status and time -- never the body, headers or query
string.

`GET /health` (no token) runs `SELECT 1`: `200 {"status": "ok", "db": "ok"}`,
or `503 {"status": "error", "db": "unreachable"}`. The service starts even
when the database does not answer (a suspended Neon compute wakes up on the
first query); `/health` says so until it does.

## Deploy behind the Cloudflare tunnel

On the Mac that runs the beta services (any user; paths below are relative
to the repo checkout):

1. Pull, then do Setup above and `alembic upgrade head`. Since api #174,
   `.env` needs `SHARE_LINK_KEY`; since api #175 the four `R2_*`
   settings for shared files (optional). The `/shared/*` routes need api
   #177's purge step, which is in this code since #177 (Sharing API above,
   Order).
2. Start it: `poc/accounts/run.sh` (or under launchd, see
   `scripts/launchd/README.md`; it is not in `start_backends.sh` yet).
3. In the beta tunnel's cloudflared config (the file the tunnel service
   runs with; see `scripts/start_tunnel.sh`) add an ingress rule before the
   final 404 rule:

   ```yaml
     - hostname: beta-accounts.miranote.app
       path: ^/usage/
       service: http_status:404
     - hostname: beta-accounts.miranote.app
       service: http://127.0.0.1:8007
   ```

   The first rule keeps the internal usage routes off the internet (see
   Usage API above).

   `127.0.0.1`, not `localhost`: `localhost` can resolve to `::1` and
   answer 502.
4. Route the hostname to the tunnel with the MiraNote Cloudflare account's
   certificate:
   `cloudflared tunnel route dns <tunnel name> beta-accounts.miranote.app`.
5. Restart the tunnel and check
   `https://beta-accounts.miranote.app/health` -> `{"status": "ok", "db": "ok"}`.
6. Beta-token metering (api #41) stays off until this step:
   `METER_BETA_TOKENS` is unset in the repo root `.env`, and every AI
   service logs `[ai_auth] beta metering off` at start. Turn it on only when
   both of these hold; until then a metered beta call would answer 503
   (accounts unreachable or no secret), or a tester at a cap would see the
   Plus paywall:
   - The accounts service is live: database migrated to head, 0004
     included (`alembic upgrade head`; before 0004, a reserve for
     `describe`, `collections_round` or `transcribe` fails the
     `ck_ai_usage_feature` check and the call answers 503),
     `curl -s 127.0.0.1:8007/health` answers
     `{"status": "ok", "db": "ok"}`, and the repo root `.env` holds the same
     `ACCOUNTS_INTERNAL_SECRET` as `poc/accounts/.env`, so no AI service
     logs `ACCOUNTS_INTERNAL_SECRET is empty` at start.
   - The iOS build testers run answers a 429 whose body has
     `"plan": "beta"` as a shared daily limit, not with the Plus paywall.

   Then set `METER_BETA_TOKENS=1` in the repo root `.env` and restart the
   five AI services (text, image, chat, voice, collections). Each logs
   `[ai_auth] beta metering on` at start. To turn it off again, remove the
   line (or set it to 0) and restart them; nothing in the database needs
   undoing.
7. **The share host** (api #179; INFRA-1 and INFRA-2). Set
   `SHARE_INSTALL_URL` in `.env` (Share page above; the other `SHARE_*`
   settings keep their defaults) and restart. In the tunnel's config, add
   before the final 404 rule:

   ```yaml
     - hostname: share.miranote.app
       path: ^/(s/[A-Za-z0-9_-]+|robots\.txt|\.well-known/apple-app-site-association)$
       service: http://127.0.0.1:8007
     - hostname: share.miranote.app
       service: http_status:404
   ```

   The service answers every route on every host, so the first rule keeps
   the share host to the page, robots.txt and the universal-link file, and
   the second turns everything else away. The service needs the Host
   header as the visitor sent it (cloudflared's default; do not set
   `httpHostHeader`). Then
   `cloudflared tunnel route dns <tunnel name> share.miranote.app`, restart
   the tunnel, and check:
   - `curl -s -o /dev/null -D - https://share.miranote.app/.well-known/apple-app-site-association`
     (a GET; the routes answer no HEAD): `200`, `content-type:
     application/json`, no `location`;
   - `curl -s https://share.miranote.app/robots.txt`: `Disallow: /`;
   - a share link from the app opens the page, in Safari on a phone
     without the app;
   - after a while, Apple's CDN has the file:
     `curl -s https://app-site-association.cdn-apple.com/a/v1/share.miranote.app`.
     It can take days; development builds can skip it with
     `applinks:share.miranote.app?mode=developer` (INFRA-2).

   In Cloudflare: no redirect on the universal-link file (Apple does not
   follow one), and no cache rule for `/s/*` (the HTML says `no-store`).
   Design 6.5 suggests a rate-limiting rule of 60 requests a minute per IP
   on `/s/*` too.

## Tests

Every test runs against a real Postgres 17 (design 8.1: never SQLite). The
tests drop and recreate every table, so they read
`ACCOUNTS_TEST_DATABASE_URL`, never `DATABASE_URL`: point it at a
throwaway database only.

```bash
docker run -d --name accounts-pg -p 55432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=accounts_test postgres:17
export ACCOUNTS_TEST_DATABASE_URL='postgresql://postgres:postgres@localhost:55432/accounts_test'
cd poc/accounts
PYTHONPATH=. .venv/bin/python -m pytest tests/ -v
```

(Homebrew works too: `brew install postgresql@17`, start it, `createdb
accounts_test`, and use that URL.) CI runs the same suite with a
`postgres:17` service container: `.github/workflows/accounts.yml`. Apple
is faked with a locally generated key served as a JWKS through
`httpx.MockTransport`, along with fake `/auth/token` and `/auth/revoke`
endpoints for deletion: the tests never reach the network beyond Postgres.
The App Store is faked the same way (`tests/fake_appstore.py`): a locally
made root CA, intermediate and leaf with Apple's OIDs sign the JWS, and the
tests trust that root by patching the committed root and its pin in
`config.py` (`FakeAppStore.trust`), with `APPSTORE_ONLINE_CHECKS=0` (no
OCSP), so Apple's real verifier runs offline. R2 is faked at the HTTP level
(`tests/fake_r2.py`): a botocore `before-send` hook answers HeadObject and
DeleteObjects with S3's codes and XML at an `.invalid` endpoint, and
presigned URLs are checked with an independent SigV4 computation. The
tests remove any `R2_*` setting from the environment first.

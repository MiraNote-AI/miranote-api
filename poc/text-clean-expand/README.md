# Text Clean & Expand POC

FastAPI service that transforms a user's free-form text using an
OpenAI-compatible LLM. Eight endpoints, each with its own prompt:

| Endpoint | Purpose |
|---|---|
| `POST /clean` | Fix typos, grammar and punctuation, and structure long text (bullet points, line breaks). Adds nothing, and leaves correct sentences as written |
| `POST /expand` | Finish the note: the note exactly as written, then one or two closing sentences |
| `POST /polish` | Final editing pass -- word choice + flow, no restructuring |
| `POST /rewrite` | Rewrite one block following the user's own instruction ("make it warmer") |
| `POST /shorten` | Produce a shorter version. `target`: 30% / 50% / tweet |
| `POST /keywords` | Extract 5-10 keywords with salience scores (1-10) |
| `POST /caption` | 1-2 sentence caption. `style`: instagram / diary / tweet |
| `POST /mood` | Page mood for the star jar: `{"mood": "joyful"/"calm"/"tender"/"low"/"tense"/"neutral"}` |

Bilingual: every text endpoint answers in the text's main language and keeps words from the other language (names, places, terms) as written. A reply in the wrong language gets one rewrite only when the text is clearly Chinese or clearly English (at least twice as many Han characters as English words, or the reverse); a mixed note is left to the model. `/keywords` keeps each term in the language it appears in; `/mood` always returns an English label.

## `POST /expand`

Expand finishes the note; it does not rewrite it (#132).

- Request: `{"text": str, "context"?: str}`. Response:
  `{"original": str, "expanded": str}`, where `expanded` is `text`
  unchanged, byte for byte, followed by the addition.
- The model is asked for the addition only: one or two sentences that
  close the note, in the writer's first-person voice, with no facts the
  note does not state. The server builds `expanded` itself: a reply that
  repeats the note has it taken off the front (comparing letters and
  digits only, so changed capitals, spaces or punctuation still count);
  a reply that stops inside the note (a repeat cut short) adds nothing;
  the reply's leading sentences that are already in the note are
  dropped (see "Repeated sentences" below). The rest is
  cut to its last two sentences (a sentence ends at `.` `!`
  `?` before a space or the end, or at the full-width ones; the full stop
  of a title or abbreviation such as `Dr.` or `e.g.` does not end one).
  The grounding check reads the addition; invented facts get one rewrite,
  and a failed rewrite is a 502 (not charged).
- A note that stops mid-sentence (no end mark on its last line): when the
  addition's first piece finishes that sentence, it is kept and the
  two-sentence cap applies to the sentences after it: `I went to the`
  followed by `park with Tom. It was sunny. I loved every minute.` keeps
  all three.
  The first piece finishes the note when it starts with a lowercase
  letter, a digit or a mark, when the note stops on a word no sentence
  ends on (`a`, `the`, `my`, `and`, `with`, `to` and a few more; a capital
  after one is a name), or when the note is Chinese (no capitals to go
  by). Otherwise it is a new sentence.
- Joining: one space after an English note, nothing after a Chinese one;
  a note with no main language goes by its last character. A note that
  ends in whitespace (a line break) keeps it, with nothing added, and an
  addition that starts with a comma or a full stop follows directly. An
  English note that stops on a letter or digit with no end mark, followed
  by a new sentence, gets a full stop at the joint: `Met Dr. Smith today`
  followed by `I feel better.` gives `Met Dr. Smith today. I feel
  better.` After a list item (a last line starting with `-`, `*`, `+`, a
  bullet, or a number such as `1.` or `2)`), the addition starts on its
  own line, separated the way the note separates its paragraphs: a blank
  line if the note has one, else a single line break. The note itself is
  never changed.
- Repeated sentences: a leading reply sentence is already in the note
  when all its words, three or more, appear in a row in the note as
  written (the last one may be cut short when the reply stops mid-word),
  or when it restates one of the note's sentences. Restating is judged on content
  words, leaving out pronouns, articles, forms of be, have and do,
  conjunctions, prepositions, a few adverbs and the common Chinese
  function characters. A sentence restates a note sentence when it has:
  - the same words, or the same content words;
  - at least three content words in common, in order, with difflib's
    ratio on the two content lists at 0.8 or more;
  - or, once the reply is repeating the note and for the note sentence
    in the same place, at least two shared content words that make 80%
    of that sentence's content words and half of the reply sentence's.

  A closing sentence that only shares a frame with the note is kept:
  `It was sunny.` after `It was fun.`, `We laughed a lot.` after `We
  talked a lot.`.
- No usable addition (an empty reply, the note repeated, reworded or cut
  short and nothing more, or an addition of marks only with no letter or
  digit, such as `Done` followed by `.`): a 502 `{"detail": "LLM reply added nothing to the note"}`,
  settled failed (not charged) like a failed grounded rewrite, and the
  service logs `Expand: the model gave no addition`. A retry usually
  brings one.

## `POST /rewrite`

The editor's free-form request ("make it warmer", "more formal", "add an
ending") applied to the block being written.

- Request: `{"text": str, "instruction": str, "context"?: str}`. `text`
  is the block, 1-3000 characters; `instruction` is the user's words,
  trimmed, 1-500 characters; `context` is optional nearby note text, at
  most 8000 characters, used for reference only and never rewritten.
  The block's cap is the lower one because the rewrite of a whole block
  has to fit in the reply's 2048 tokens (about 3400 Chinese characters
  on deepseek-chat), and a longer reply would outlast Cloudflare's 100 s
  timeout in front of the beta. The caps count Unicode code points (Python's `len`), not bytes: a
  Chinese character is one, an emoji with a skin tone or a variation
  selector (U+FE0F) is two or more, though Swift's `String.count` calls
  it one. A client cutting to the cap counts `unicodeScalars`.
- Response: `{"original": str, "rewritten": str}`, in the block's
  language whatever the instruction's language.
- Errors: 422 for an empty or missing `instruction` / `text` or a field
  over its cap; 502 (not charged) when the model call fails or its reply
  comes back empty or cut off at max_tokens. Auth and metering are the
  gate's (`ai_auth.py`): 401 `missing_token` / `invalid_token` /
  `token_expired` / `unknown_user`; 429 `quota` with `feature: "expand"`
  (the cap /expand and /polish share; the paywall), 429 `rate_limited`
  (per-user per-minute limit; retry, not the paywall); 409
  `duplicate_request`; 503 `accounts_unavailable` / `service_paused`.
- The instruction and context reach the model as tagged data in the user
  turn; the prompt (`prompts/rewrite.txt`) refuses to take instructions
  from them beyond the edit itself.

## Selected words (`/clean`, `/rewrite`, `/expand`)

The app can run Clean up, Rewrite and Expand on words selected inside the
block being written (miranote-ios #238). Every new field is optional:
without them each route behaves exactly as above, byte for byte, and
`/polish` takes none.

- `before`, `after`: the rest of the block on each side of the selected
  words, which are `text`; `before + text + after` is the whole block.
  `""` means the selection touches the block's start or end. At most 4000
  code points each (the app cuts the far end and keeps its own full copy).
  Either one present (not `null`) turns selection mode on.
- `/clean` and `/rewrite`: the model sees `<before>`, `<selection>` and
  `<after>` (with `/rewrite`'s `<request>` first and `<context>` last;
  `/clean` still ignores `context`) and `prompts/selection.txt` after the
  route's prompt; `/clean` adds one line: fix only inside the selection.
  The response keeps its keys: `original` is the selected words and
  `cleaned` / `rewritten` their replacement, which the app splices in.
  The server fits the replacement to the words around it:
  - an echo of the end of `before` at its start, or of the start of
    `after` at its end (two words or more, letters and digits compared),
    is taken off;
  - unless the selection is whole lines, line breaks become one space
    (nothing in Chinese);
  - after a `before` that stops mid-sentence, a lowercase selection's
    replacement loses a capital that names no one (`The` -> `the`;
    names, `I` and words in capitals keep theirs);
  - a selection with no end mark, followed by words that carry its
    sentence on (lowercase, a mark or Han), gets a replacement with no
    end mark either; closing quotes and brackets stay.
  The language check follows the selection. A replacement that is empty
  after fitting is a 502 `{"detail": "LLM reply left nothing for the
  selected words"}` (not charged); `/clean` in selection mode also
  answers 502 for an empty or cut reply, as `/rewrite` does.
- `/expand` also takes `until_insert`: the start of `after` up to the
  insert point, which the app computes (the end of the sentence, line or
  list in which the selection ends). It must be a prefix of `after`
  (422 otherwise, and 422 when it is set without `after`).
  - Only whitespace after the insert point: today's Expand on the whole
    block, exactly as if the app had posted `{"text": block}`.
  - Otherwise insert mode, with `prompts/expand_insert.txt` and the note
    as `<note>before<selected>text</selected>until_insert<insert/>rest</note>`.
    One or two sentences about what the selected words describe: how the
    writer feels about it, what it meant to them, or details the note
    already gives. No new sensory or physical details, judgements, causes
    or effects, and no action moved to someone else. The fact check reads
    the plain block with its own, stricter checker prompt, which also lists
    those (today's Expand keeps its checker). In the block's main language.
    Clauses copied word for word from the note go first: at the start,
    any clause of the sentence before the insert point; anywhere, a whole
    sentence of the block (from four Han or kana characters, or two Latin
    words, so shared names stay). Then sentences that repeat the note
    before the insert point or restate or pre-empt the words after it are
    dropped (the same content-word checks as above), and the FIRST two of
    the rest are kept. They end with an
    end mark, start with a capital after a sentence end when the writer
    uses capitals, and go on their own line after a line with no end mark
    or a list. The response adds `added`, the exact characters inserted:
    `{"original": block, "expanded": head + added + rest, "added": added}`,
    where head is `before + text + until_insert`. Nothing else in the
    block changes. No usable addition is the usual 502, not charged.

## Setup

```bash
cd poc/text-clean-expand
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env  # fill in LLM_API_KEY
```

## Run

```bash
PYTHONPATH=../.. .venv/bin/python3 -m uvicorn main:app --port 8001 --reload
```

UI at <http://localhost:8001/>. Or use `./start-all.sh` at the repo root to bring up all four POCs.

## Curl examples

```bash
curl -s -X POST http://localhost:8001/polish \
  -H 'Content-Type: application/json' \
  -d '{"text":"morning light warm. coffee strong. happy."}' | python3 -m json.tool

curl -s -X POST http://localhost:8001/rewrite \
  -H 'Content-Type: application/json' \
  -d '{"text":"morning light. coffee.","instruction":"make it warmer"}' | python3 -m json.tool

curl -s -X POST http://localhost:8001/shorten \
  -H 'Content-Type: application/json' \
  -d '{"text":"long text here","target":"tweet"}' | python3 -m json.tool

curl -s -X POST http://localhost:8001/keywords \
  -H 'Content-Type: application/json' \
  -d '{"text":"We shipped voice transcription beta to 10 partners.","max":5}' | python3 -m json.tool

curl -s -X POST http://localhost:8001/caption \
  -H 'Content-Type: application/json' \
  -d '{"text":"Long journal entry...","style":"diary"}' | python3 -m json.tool

curl -s -X POST http://localhost:8001/mood \
  -H 'Content-Type: application/json' \
  -d '{"text":"Picnic with Mia in the park. Photo: two kids laughing."}' | python3 -m json.tool
```

## Tests

```bash
cd /Users/mengjia/MiraNote/miranote-api/poc/text-clean-expand
PYTHONPATH=. .venv/bin/python3 -m pytest tests/ -v
```

## Quote action (NEW, depends on retrieval server)

The 7th Text-tab action -- `Quote` -- does NOT call this server.
Instead it calls the retrieval POC at `http://localhost:8004/quotes`
(see `poc/retrieval/`). Make sure that server is running, or use
`./start-all.sh` from the repo root.

Sub-controls: `Lang` (auto / en / zh / both) and `Max` (1-5).
Result is rendered as quote cards with author, source, match %, and a
one-sentence "why" line. Zero matches is a valid response.

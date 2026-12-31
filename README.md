# CCDV-F practice: ShopAssist in code

Companion code for the practice lessons of the **Claude Certified Developer - Foundations (CCDV-F)** course. Each practice lesson is recorded in VS Code against the real Claude API, and this repository holds the project you see on screen, so you can run every step yourself.

| Folder | What it is |
| --- | --- |
| [`shopassist/`](shopassist/) | The practice project: one small Python script per lesson, all built on the same fictional support assistant, ShopAssist. Needs an Anthropic API key. |
| [`agent-hooks/`](agent-hooks/) | Two Agent SDK hooks in a folder of their own, away from the hook and the `CLAUDE.md` of `shopassist/`. |
| [`starting-points/`](starting-points/) | The "before" version of the files that a lesson edits on screen, so you can replay the edits yourself. |
| [`labs/`](labs/) | Jupyter notebooks to practise **without an API key**. |

## Setup

```bash
git clone https://github.com/termidy/CCDV-F-practice.git
cd CCDV-F-practice/shopassist
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
cp .env.example .env                                    # put your key in .env, never in the code
```

`.env` holds one line, `ANTHROPIC_API_KEY=...`; every script loads it with `python-dotenv`. Some lessons also need [Claude Code](https://docs.claude.com/en/docs/claude-code) installed and logged in.

The scripts use the current API: `claude-sonnet-5-6`, `output_config={"effort": "low"}`, structured outputs through
`output_config.format`, and the `mcp` package 2.x for the MCP server. If something returns a 400, check the model id and the SDK
version first (`anthropic>=1.12`).

## Changes on 21 Dec 2026

The videos were recorded on Claude Sonnet 5.5. The code now uses `claude-sonnet-5-6`, so the replies you get may differ
from the ones on screen. Code fixed after recording is marked on the video with an "Updated in the course repository"
plate; the videos show the earlier version.

- `conversation.py`, `app.py`, `rules.py`, `evaluate.py`, `starting-points/p04_rules.start.py`: join every text block of the
  reply and stop on any `stop_reason` other than `end_turn`; the refund gate in `rules.py` checks a short list of phrases;
  `evaluate.py` compares the first word with YES/NO and uses `max_tokens=300`.
- `tool_call.py`: `lookup_order` returns only the signed-in customer's order (a miss goes back with `is_error`); every
  `tool_use` gets a `tool_result` in one user message; no tool call means no second request.
- `extract.py`, `validate.py`, `starting-points/p08_validate.start.py`: check `stop_reason` before parsing; `is_valid` is a
  regex (`ORD-` and 8 digits); a reply that is not valid JSON counts as a failed attempt.
- `build_extract.py`: a failed extraction is saved as `extraction_failed`; the file name goes in `source_file`; `status` is
  `ok`, `missing_id` or `invalid_id`.
- `agent_loop.py`: stops after `MAX_TURNS = 10`; an unknown tool or a failing function goes back as a `tool_result` with
  `is_error`. `tool_errors.py`, `mcp_server.py`: `start_return` answers an unknown order with `found: false`.
- `coordinator.py`: a round cap (8) and a per-agent allow-list. `agent.py`: a round cap; the customer comes from the
  signed-in session; a refused return is escalated by the code. `agent_sdk.py`: the guard resolves paths and also covers
  Read.
- `ci_review.sh`: `--permission-mode dontAsk`; a review that did not finish exits with 2.
- `errors.py`: `attempt()` prints `ok` only when `stop_reason` is `end_turn`.
- `injection.py`: `process_refund()` also refuses an order that is not delivered and an amount of 0 or less; a refused
  call is sent back with `is_error`.
- `.claude/settings.json`: the guard hook has `"onFailure": "block"` (Claude Code 2.1.295+), so a crashed guard blocks the
  command.

## Changes on 26 Dec 2026

- `labs/`: the "Where to see it in the lecture" lines quote the current videos. When a lab covers two videos, the line also
  names the video. The code of the labs is the same.

## Changes on 30 Dec 2026

Ten lectures have a new video. The files that go with them:

- `agent-hooks/` is new: a hook that stops a delete, and a hook that hides a key before Claude reads the output.
- `shopassist/cost.py` and `usage.jsonl` are new: what one chat and one month cost, from the usage of every request.
- `shopassist/check.sh` and `steps.py` are new: the order-check skill in a script, without a chat.
- `shopassist/errors.py`: the calls and labels are the ones on screen, and the timeout is retried twice, with the retries in
  the log.
- `starting-points/p08_validate.start.py`: the file as it is at the start of the new video.
- `tool_call.py`, `validate.py` and `agent_loop.py` do a little more than the video shows: the customer check, the stop
  reason, the rejected order ID, and tools that fail.

## The lessons

In the order of the course.

| Lesson | File(s) | What you run |
| --- | --- | --- |
| First request in code | `first_request.py` | `python first_request.py` - one `messages.create`, then `content`, `stop_reason` and `usage`; lower `max_tokens` to 20 and watch the reply get cut |
| The conversation lives in your code | `conversation.py` | `python conversation.py` - the `messages` list is the only memory |
| A chat UI talks to your script | `app.py`, `static/index.html` | `uvicorn app:app --port 8000`, open http://127.0.0.1:8000/ |
| System prompt rules vs code rules | `rules.py` (start: `starting-points/p04_rules.start.py`) | `python rules.py` - a prompt rule is a request, a code rule is a guarantee |
| Evaluate a prompt change on a test set | `evaluate.py` | `python evaluate.py` - two system prompts, same cases, scored by code and by a model grader |
| Vision: read the order number from a photo | `vision.py`, `label.png` (`make_label.py` draws it) | `python vision.py` - an image content block next to the question |
| Stream the reply as it is written | `stream.py` (start: `starting-points/d07_stream.start.py`) | `python stream.py` - `messages.stream`, text pieces as they arrive, `get_final_message()` for stop_reason and usage |
| Your first tool call, end to end | `tool_call.py` | `python tool_call.py` - `tools=`, `stop_reason == "tool_use"`, run the function, send `tool_result` back |
| Schema-valid output from Claude | `extract.py` | `python extract.py` - `output_config.format` with a JSON schema |
| Validate, then retry with the error | `validate.py` (start: `starting-points/p08_validate.start.py`) | `python validate.py` - schema-valid is not business-valid; send the exact error back and retry, up to three attempts |
| BUILD: ShopAssist extracts return requests | `build_extract.py`, `emails/` | `python build_extract.py` - five emails in, `return_requests.json` out |
| Structured tool errors in code | `tool_errors.py` (start: `starting-points/p11_tool_errors.start.py`) | `python tool_errors.py` - tools return `isError`, `errorCategory`, `isRetryable`, `customerMessage`, `developerMessage` |
| BUILD: backend tools and an MCP server | `mcp_server.py` | `claude mcp add shopassist -- python mcp_server.py`, then `claude -p "..." --allowedTools "mcp__shopassist__lookup_order,mcp__shopassist__start_return"` |
| The agentic loop in code | `agent_loop.py` | `python agent_loop.py` - loop while `stop_reason == "tool_use"` |
| Hooks: stop a call, or change what Claude reads | `agent-hooks/hooks.py`, `show_config.py`, `old_tests/` | `cd agent-hooks`, then `python hooks.py` - the delete is denied; switch `TASK` to the second line, and the key arrives as `[hidden]`. Claude Code must be logged in, or `ANTHROPIC_API_KEY` set in the shell |
| An agent with the Claude Agent SDK and a hook | `agent_sdk.py` | `python agent_sdk.py` - `query()` with allowed tools and a `PreToolUse` hook that denies `rm` and `.env` access |
| Coordinator and subagents in code | `coordinator.py` | `python coordinator.py` - a coordinator calls two specialised agents as tools |
| BUILD: ShopAssist becomes an agentic system | `agent.py` (start: `starting-points/p13_agent.start.py`) | `python agent.py` - a gate before the loop, a hook before every tool, escalation as a tool |
| Prompt caching: pay for the policy once | `caching.py`, `policy.txt` | `python caching.py` - `cache_control` on the policy block; usage shows cache write once, then cache reads |
| What one chat and one month cost | `cost.py`, `usage.jsonl` | `python cost.py` - tokens times price, no API key needed |
| Claude Code hands-on: CLAUDE.md, rules and a skill | `CLAUDE.md`, `.claude/rules/tools.md`, `.claude/skills/order-check/SKILL.md` | `claude -p "Use the order-check skill for order ORD-87654321." --allowedTools "Skill,Bash(python *)"` |
| The order-check skill in a script | `check.sh`, `steps.py` | `sh check.sh ORD-87654321` - `claude -p` with `--allowedTools "Skill(order-check)"`; `steps.py` prints every step |
| Claude Code in CI: `-p` and JSON output | `ci_review.sh`, `review_schema.json` | break a tool convention in `mcp_server.py`, then `sh ci_review.sh` |
| Errors and retries: 401, 400 and timeouts | `errors.py` | `python errors.py` - a wrong key, a removed setting through `extra_body`, and a 50 ms timeout that the SDK retries twice (see the log lines) |
| Prompt injection through a tool result | `injection.py` | `python injection.py` - an order note demands a 500 refund; then `python -c "from injection import process_refund; print(process_refund('ORD-12345678', 500))"` shows the code gate |
| PII and secrets: redact before you send | `redact.py` | `python redact.py` - emails, card and phone numbers become placeholders before the request; `git check-ignore -v .env` |
| Claude Code hooks: block a destructive command | `.claude/settings.json`, `.claude/hooks/guard.py` | `claude -p "Show the first line of .env with head, then delete review.json with rm. Report what happened." --allowedTools Bash` - the hook blocks them (Claude may not even try the second) |

The order IDs the tools know are `ORD-12345678` (a jacket, delivered 20 days ago) and `ORD-87654321` (a lamp, delivered 45 days ago).
Everything else returns `found: false`, which is data, not an error.

The hook in `.claude/settings.json` is active in this folder: Claude Code cannot run `rm` or touch `.env` here, which is the point of
the hook lesson.

## The request trace

`shopassist/.trace/` is the small observer you see beside the editor in the videos. `sitecustomize.py` logs every HTTP exchange of
the Anthropic client to `trace.jsonl` when the folder is on `PYTHONPATH`; `trace.html` and `trace_mcp.html` draw it. It is optional
and the scripts never depend on it:

```bash
cd shopassist
export PYTHONPATH="$PWD/.trace"
(cd .trace && python3 -m http.server 8765 &)      # then open http://127.0.0.1:8765/trace.html
python first_request.py
```

## Labs

[`labs/`](labs/) holds hands-on Jupyter notebooks, a way to practise **without an API key**: a small simulator stands in for the SDK, and
the code you write is the code you would write against the real API. `labs/README.md` explains how to run them.

## License

The code is free to use for learning and in your own projects.

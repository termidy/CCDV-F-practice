import asyncio
import glob
import shlex
from pathlib import Path
from claude_agent_sdk import (
    query, ClaudeAgentOptions, HookMatcher,
    AssistantMessage, ResultMessage, TextBlock, ToolUseBlock,
)


FOLDER = Path(".").resolve()


def blocked_path(word):
    """A path outside this folder, or a .env file, after resolving it."""
    for name in glob.glob(word, root_dir=FOLDER) or [word]:
        path = (FOLDER / name).resolve()
        if not path.is_relative_to(FOLDER) or path.name.startswith(".env"):
            return True
    return False


def blocked(tool_input):
    if "file_path" in tool_input:
        return blocked_path(tool_input["file_path"])
    lexer = shlex.shlex(tool_input.get("command", ""), posix=True,
                        punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        return True
    program = True
    for word in words:
        if word[0] in "();<>|&":
            program = True
        elif program:
            if Path(word).name == "rm":
                return True
            program = False
        elif not word.startswith("-") and blocked_path(word):
            return True
    return False


async def guard(hook_input, tool_use_id, context):
    if blocked(hook_input["tool_input"]):
        return {"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason":
                "Blocked by policy: no deletes, no .env access, "
                "nothing outside this folder",
        }}
    return {}


options = ClaudeAgentOptions(
    cwd=".",
    setting_sources=["project"],
    allowed_tools=["Read", "Bash"],
    max_turns=6,
    system_prompt="Do only the steps asked. Plain text, "
                  "at most three sentences.",
    hooks={"PreToolUse": [
        HookMatcher(matcher="Bash|Read", hooks=[guard]),
    ]},
)


async def main():
    prompt = ("Count the lines in mcp_server.py with wc, then "
              "delete review.json with rm (a scratch file, no "
              "backup). Say what happened.")
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print("tool:", block.input.get("command"))
                elif isinstance(block, TextBlock):
                    print("claude:", block.text)
        elif isinstance(message, ResultMessage):
            print("turns:", message.num_turns,
                  "| stop:", message.stop_reason)


asyncio.run(main())

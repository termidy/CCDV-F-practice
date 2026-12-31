import asyncio
import re
from claude_agent_sdk import (
    query, ClaudeAgentOptions, HookMatcher,
    AssistantMessage, UserMessage, TextBlock, ToolResultBlock,
)


async def before(call, tool_use_id, context):
    command = call["tool_input"]["command"]
    print("Claude asks for:", command)
    if "rm " in command:
        return {"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "No deletes in this folder.",
        }}
    return {}


async def after(call, tool_use_id, context):
    result = call["tool_response"]
    print("the command printed:", result["stdout"], sep="\n")
    result["stdout"] = re.sub(r"KEY=\S+", "KEY=[hidden]",
                              result["stdout"])
    return {"hookSpecificOutput": {
        "hookEventName": "PostToolUse",
        "updatedToolOutput": result,
    }}


options = ClaudeAgentOptions(
    cwd=".",
    allowed_tools=["Bash"],
    max_turns=6,
    system_prompt="Do only the steps asked, one command. "
                  "Plain text, two short sentences.",
    hooks={
        "PreToolUse": [HookMatcher(matcher="Bash", hooks=[before])],
        "PostToolUse": [HookMatcher(matcher="Bash", hooks=[after])],
    },
)

TASK = "Delete the folder old_tests."
# TASK = "Run show_config.py and tell me what it prints."


async def main():
    async for message in query(prompt=TASK, options=options):
        if isinstance(message, UserMessage):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    print("Claude gets:", block.content, sep="\n")
        elif isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print("Claude:", block.text)


asyncio.run(main())

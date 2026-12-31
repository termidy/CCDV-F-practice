import logging
import anthropic
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic(max_retries=2, timeout=30)

MODEL = "claude-sonnet-5-6"
QUESTION = "Can I return a jacket after twenty days?"


def ask(client, extra_body=None):
    return client.messages.create(
        model=MODEL,
        max_tokens=100,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": QUESTION}],
        extra_body=extra_body,
    )


def attempt(label, client, extra_body=None):
    try:
        response = ask(client, extra_body)
        # No error means the API answered, not that the reply is complete:
        # a reply cut off at max_tokens also comes back with status 200.
        if response.stop_reason == "end_turn":
            print(f"{label}: ok")
        else:
            print(f"{label}: no error, but stop_reason {response.stop_reason}")
    except anthropic.APIStatusError as e:
        print(f"{label}: {type(e).__name__} {e.status_code}")
        print("   ", e.body["error"]["message"][:66])
    except anthropic.APIConnectionError as e:
        print(f"{label}: {type(e).__name__}")


attempt("good request", client)
attempt("wrong key", Anthropic(api_key="sk-ant-wrong-key"))

attempt("old setting", client, extra_body={"temperature": 0.2})

logging.basicConfig(format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("anthropic").setLevel(logging.INFO)
attempt("too slow", client.with_options(timeout=0.05))

"""Terminal interface. Run with: alfred"""

import sys

from .core import Intern, LLMError, describe_tool_use


def main() -> None:
    try:
        intern = Intern()
    except (LLMError, ValueError) as err:  # e.g. unknown provider, or no model set
        sys.exit(f"Config problem: {err}")
    if intern.asleep:
        print(f"(No API key for '{intern.settings.provider}', so the intern is asleep.)")
    else:
        print(f"(using {intern.describe()})")

    history: list[dict] = []  # the API has no memory; this list is it
    summary: str | None = None  # older turns, compressed (see core.py)
    print("Alfred's Intern reporting for duty. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break

        history.append({"role": "user", "content": user_input})
        try:
            turn = intern.reply(history, summary)
        except LLMError as err:
            history.pop()  # drop the failed turn so the history stays valid
            print(f"\n[error] LLM API call failed: {err}\n")
            continue
        reply, summary = turn.reply, turn.summary
        del history[: turn.dropped]  # those messages now live in the summary
        history.append({"role": "assistant", "content": reply.text})

        for use in turn.tools_used:  # watch the model's decisions
            print(f"  [tool] {describe_tool_use(use)}")
        print(f"\nhim> {reply.text}\n")
        note = f" | summarized {turn.dropped} older messages" if turn.dropped else ""
        print(
            f"[tokens in: {reply.input_tokens} | out: {reply.output_tokens} | "
            f"stop_reason: {reply.stop_reason}{note}]\n"
        )


if __name__ == "__main__":
    main()

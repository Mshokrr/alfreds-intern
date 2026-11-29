"""Terminal interface. Run with: alfred"""

import sys

from .core import Intern, LLMError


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
            reply = intern.reply(history)
        except LLMError as err:
            history.pop()  # drop the failed turn so the history stays valid
            print(f"\n[error] LLM API call failed: {err}\n")
            continue
        history.append({"role": "assistant", "content": reply.text})

        print(f"\him> {reply.text}\n")
        print(
            f"[tokens in: {reply.input_tokens} | out: {reply.output_tokens} | "
            f"stop_reason: {reply.stop_reason}]\n"
        )


if __name__ == "__main__":
    main()

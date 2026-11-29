"""Terminal interface. Run with: alfred"""

import sys

from .core import Intern


def main() -> None:
    try:
        intern = Intern()
    except RuntimeError as err:
        sys.exit(str(err))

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
        reply = intern.reply(history)
        history.append({"role": "assistant", "content": reply.text})

        print(f"\nintern> {reply.text}\n")
        print(
            f"[tokens in: {reply.input_tokens} | out: {reply.output_tokens} | "
            f"stop_reason: {reply.stop_reason}]\n"
        )


if __name__ == "__main__":
    main()

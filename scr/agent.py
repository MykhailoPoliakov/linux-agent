import argparse
import json
import sys
from pathlib import Path

from ollama import Message, ResponseError, chat

from .prompts import MODEL, REVIEW_FORMAT, REVIEW_PROMPT, SYSTEM_PROMPT
from .terminal import BashTerminal, color
from .tools import TOOLS, UserInputInterrupted, ask_user, read_user_input, run_bash


class CompletionReviewError(Exception):
    pass


def review_completion(messages: list[Message], user_request: str) -> tuple[bool, str]:
    review_messages = [
        Message(role="system", content=REVIEW_PROMPT),
        *messages[1:],
        Message(
            role="user",
            content=f"Review the current turn. The actual user request is: {user_request}",
        ),
    ]
    response = chat(
        model=MODEL,
        messages=review_messages,
        format=REVIEW_FORMAT,
        think=False,
        options={"temperature": 0},
    )
    try:
        review = json.loads(response.message.content or "")
    except json.JSONDecodeError as error:
        raise CompletionReviewError("Completion check returned invalid JSON.") from error
    if (
        not isinstance(review, dict)
        or type(review.get("complete")) is not bool
        or not isinstance(review.get("reason"), str)
        or not review["reason"].strip()
    ):
        raise CompletionReviewError("Completion check returned an invalid result.")
    return review["complete"], review["reason"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with an Ollama-powered Linux agent.")
    parser.add_argument("directory", help="Starting directory for Bash commands")
    parser.add_argument(
        "-a",
        "--auto-approve",
        action="store_true",
        help="Run commands without asking for approval",
    )
    args = parser.parse_args()
    directory = Path(args.directory).expanduser().resolve()
    if not directory.is_dir():
        parser.error(f"not a directory: {directory}")

    approval_instruction = (
        "The user enabled automatic execution; commands run without approval."
        if args.auto_approve
        else "Each command requires user approval."
    )
    messages = [
        Message(
            role="system",
            content=SYSTEM_PROMPT.format(
                directory=directory, approval_instruction=approval_instruction
            ),
        )
    ]
    print(f"Starting directory: {directory}")
    print("Commands can access the host outside this directory. Type 'exit' to quit.")
    if args.auto_approve:
        print(color("Warning: commands, including sudo, run without approval.", "33"))
    print("Ctrl+C exits while answering, or stops the agent's current response or command.")
    terminal = BashTerminal(directory)
    try:
        while True:
            try:
                user_input = read_user_input(f"\n{color('You:', '36')} ").strip()
            except EOFError:
                print()
                break
            if user_input.lower() in ("exit", "quit"):
                break
            if not user_input:
                continue

            messages.append(Message(role="user", content=user_input))
            command_denied = False
            try:
                while True:
                    print(color("\nThinking... (Ctrl+C to stop)", "90"), flush=True)
                    response = chat(model=MODEL, messages=messages, tools=TOOLS, think=False)
                    messages.append(response.message)
                    if not response.message.tool_calls:
                        if command_denied:
                            response.message.content = (
                                "A command was denied, so the task may be incomplete. "
                                "Check the results before continuing."
                            )
                            print(f"\n{color('Assistant:', '32')} {response.message.content}")
                            break
                        if not response.message.content or not response.message.content.strip():
                            print(color("\nNo answer was provided; continuing.", "33"))
                            messages.append(
                                Message(
                                    role="user",
                                    content="Internal completion check: No answer was provided. "
                                    "Continue working or answer the original request.",
                                )
                            )
                            continue
                        print(color("\nChecking progress... (Ctrl+C to stop)", "90"), flush=True)
                        complete, reason = review_completion(messages, user_input)
                        if complete:
                            print(f"\n{color('Assistant:', '32')} {response.message.content}")
                            break
                        print(color(f"\nMore work needed: {reason}", "33"))
                        messages.append(
                            Message(
                                role="user",
                                content=(
                                    "Internal completion check: "
                                    f"{reason} Continue working on the original request. "
                                    "Do not repeat a denied command without permission."
                                ),
                            )
                        )
                        continue

                    if response.message.content:
                        print(f"\n{color('Assistant:', '32')} {response.message.content}")

                    interrupted = False
                    for call in response.message.tool_calls:
                        tool_args = call.function.arguments
                        try:
                            if interrupted:
                                result = "Cancelled by the user."
                            elif call.function.name == "run_bash":
                                command = tool_args.get("command")
                                if not isinstance(command, str) or not command.strip():
                                    result = "Error: command must be a non-empty string."
                                else:
                                    result, interrupted = run_bash(
                                        command, terminal, auto_approve=args.auto_approve
                                    )
                                    if result == "Command denied by the user; it was not run.":
                                        command_denied = True
                            elif call.function.name == "ask_user":
                                question = tool_args.get("question")
                                options = tool_args.get("options", [])
                                if not isinstance(question, str) or not question.strip():
                                    result = "Error: question must be a non-empty string."
                                elif not isinstance(options, list) or not all(
                                    isinstance(option, str) for option in options
                                ):
                                    result = "Error: options must be a list of strings."
                                else:
                                    result = ask_user(question, options)
                            else:
                                result = f"Unknown tool: {call.function.name}"
                        except KeyboardInterrupt:
                            result = "Cancelled by the user."
                            interrupted = True
                        messages.append(
                            Message(role="tool", tool_name=call.function.name, content=result)
                        )
                    if interrupted:
                        print("\nCancelled.")
                        break
            except KeyboardInterrupt:
                print("\nCancelled.")
            except (ConnectionError, ResponseError) as error:
                print(f"\nOllama error: {error}", file=sys.stderr)
            except CompletionReviewError as error:
                print(f"\n{error} The response was not verified.", file=sys.stderr)
    except UserInputInterrupted:
        print("\nStopped.")
    finally:
        terminal.close()

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from ollama import Message, chat


MODEL = "huihui_ai/qwen3-abliterated:8b"
MAX_TOOL_ROUNDS = 10
MAX_OUTPUT_BYTES = 16_000
COMMAND_TIMEOUT = 120

SYSTEM_PROMPT = """You are a Linux assistant helping the user work on their system.
Use the run_bash tool when you need to inspect or change files or run commands.
Every command is presented to the user for approval before execution.
Commands run in separate Bash processes, starting in the selected directory:
{directory}
The directory is a starting point, not a security boundary: commands, including
sudo commands, can access the rest of the host system. Use sudo when necessary.
Never ask the user to type a password into the chat or include one in a command.
Sudo may prompt the user directly in their terminal.
Command input is not interactive; avoid commands that require input from stdin.
Check command results, report failures accurately, and do not claim changes were
made when a command was denied or failed. Summarize your work to the user."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a Bash command after the user approves it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The Bash command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]


def run_bash(command: str, directory: Path) -> str:
    print(f"\nProposed command (working directory: {directory}):\n{command}")
    if input("Run this command? [y/N] ").strip().lower() not in ("y", "yes"):
        return "Command denied by the user; it was not run."

    with tempfile.TemporaryFile() as output:
        try:
            result = subprocess.run(
                ["bash", "-c", command],
                cwd=directory,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=COMMAND_TIMEOUT,
                check=False,
            )
            status = f"Exit code: {result.returncode}"
        except subprocess.TimeoutExpired:
            status = f"Command timed out after {COMMAND_TIMEOUT} seconds."
        except OSError as error:
            return f"Failed to run command: {error}"

        output.seek(0)
        data = output.read(MAX_OUTPUT_BYTES + 1)
        text = data[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        if len(data) > MAX_OUTPUT_BYTES:
            text += "\n[Output truncated]"
        return f"{status}\n{text}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with an Ollama-powered Linux agent.")
    parser.add_argument("directory", help="Starting directory for Bash commands")
    args = parser.parse_args()
    directory = Path(args.directory).expanduser().resolve()
    if not directory.is_dir():
        parser.error(f"not a directory: {directory}")

    messages = [Message(role="system", content=SYSTEM_PROMPT.format(directory=directory))]
    print(f"Starting directory: {directory}")
    print("Commands can access the host outside this directory. Type 'exit' to quit.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except EOFError:
            print()
            break
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        messages.append(Message(role="user", content=user_input))
        for _ in range(MAX_TOOL_ROUNDS):
            response = chat(model=MODEL, messages=messages, tools=TOOLS, think=False)
            messages.append(response.message)
            if response.message.content:
                print(f"\nAssistant: {response.message.content}")
            if not response.message.tool_calls:
                break

            for call in response.message.tool_calls:
                command = call.function.arguments.get("command")
                if call.function.name != "run_bash":
                    result = f"Unknown tool: {call.function.name}"
                elif not isinstance(command, str) or not command.strip():
                    result = "Error: command must be a non-empty string."
                else:
                    result = run_bash(command, directory)
                print(f"\n{result}")
                messages.append(
                    Message(role="tool", tool_name=call.function.name, content=result)
                )
        else:
            print(f"\nStopped after {MAX_TOOL_ROUNDS} tool rounds. You can continue chatting.")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace") #type: ignore
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")

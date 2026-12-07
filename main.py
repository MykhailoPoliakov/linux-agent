import argparse
import codecs
import errno
import os
import pty
import select
import shlex
import signal
import sys
import termios
import tty
import uuid
from pathlib import Path

from ollama import Message, ResponseError, chat


MODEL = "huihui_ai/qwen3-abliterated:8b"
MAX_OUTPUT_BYTES = 16_000

SYSTEM_PROMPT = """You are a Linux assistant helping the user work on their system.
Use run_bash to inspect or change files and run commands. Each command requires
user approval. You may make as many tool calls as needed to complete a request.
The commands share a persistent interactive Bash terminal, initially in:
{directory}
The directory is a starting point, not a security boundary: commands, including
sudo, can access the rest of the host system. Use sudo when necessary.
The user can interact with terminal prompts directly. Never ask the user to type
a password into the chat or include a password in a command.
Use ask_user when you need the user to make a choice or answer a question.
Provide short numbered options when useful; the user can choose an option,
provide a different answer, or skip the question.
Check command results and report failures, denied commands, and skipped answers
accurately. Summarize your work to the user."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a command in the persistent Bash terminal after user approval.",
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
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask the user a question, optionally with choices.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to ask."},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Choices the user can select by number.",
                    },
                },
                "required": ["question"],
            },
        },
    },
]


def color(text: str, code: str) -> str:
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ:
        return f"\033[{code}m{text}\033[0m"
    return text


class BashTerminal:
    def __init__(self, directory: Path) -> None:
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(directory)
                env = os.environ.copy()
                env.update(PS1="", PS2="", PROMPT_COMMAND="", HISTFILE="/dev/null")
                os.execvpe("bash", ["bash", "--noprofile", "--norc", "--noediting", "-i"], env)
            except OSError as error:
                print(f"Failed to start Bash: {error}", file=sys.stderr, flush=True)
                os._exit(1)

        self.closed = False
        attributes = termios.tcgetattr(self.fd)
        attributes[3] &= ~termios.ECHO
        termios.tcsetattr(self.fd, termios.TCSANOW, attributes)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        os.close(self.fd)
        try:
            os.kill(self.pid, signal.SIGHUP)
        except ProcessLookupError:
            pass
        os.waitpid(self.pid, 0)

    def run(self, command: str) -> tuple[str, bool]:
        token = uuid.uuid4().hex
        marker = f"\x1eAGENT_{token}:".encode()
        prompt = (
            f"_agent_status=$?; stty -echo; PROMPT_COMMAND=; "
            f"printf '\\036AGENT_{token}:%s\\037' \"$_agent_status\""
        )
        finished_prompt = (
            f"stty -echo; PROMPT_COMMAND=; "
            f"printf '\\036AGENT_{token}:%s\\037' \"$_agent_status\""
        )
        line = (
            f"PROMPT_COMMAND={shlex.quote(prompt)}; stty echo; "
            f"eval {shlex.quote(command)}; _agent_status=$?; "
            f"PROMPT_COMMAND={shlex.quote(finished_prompt)}\n"
        )
        try:
            os.write(self.fd, line.encode())
        except OSError as error:
            if error.errno != errno.EIO:
                raise
            message = "Bash terminal is no longer available; restart the agent."
            print(color(message, "31"))
            return message, False

        stdin_fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        original_terminal = termios.tcgetattr(stdin_fd) if stdin_fd is not None else None
        if stdin_fd is not None:
            tty.setraw(stdin_fd)

        pending = bytearray()
        captured = bytearray()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        interrupted = False

        def display(data: bytes) -> None:
            if not data:
                return
            captured.extend(data[: max(0, MAX_OUTPUT_BYTES + 1 - len(captured))])
            sys.stdout.write(decoder.decode(data))
            sys.stdout.flush()

        try:
            while True:
                readers = [self.fd]
                if stdin_fd is not None:
                    readers.append(stdin_fd)
                ready, _, _ = select.select(readers, [], [])
                if stdin_fd is not None and stdin_fd in ready:
                    data = os.read(stdin_fd, 1024)
                    if data:
                        if b"\x03" in data:
                            interrupted = True
                        os.write(self.fd, data)
                if self.fd not in ready:
                    continue
                try:
                    data = os.read(self.fd, 4096)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    data = b""
                if not data:
                    display(bytes(pending))
                    print(color("\nBash terminal exited before the command completed.", "31"))
                    return "Bash terminal exited before the command completed.", interrupted
                pending.extend(data)
                start = pending.find(marker)
                if start >= 0:
                    end = pending.find(b"\x1f", start + len(marker))
                    if end >= 0:
                        display(bytes(pending[:start]))
                        status = pending[start + len(marker) : end].decode("ascii", "replace")
                        output = bytes(captured[:MAX_OUTPUT_BYTES]).decode("utf-8", "replace")
                        if len(captured) > MAX_OUTPUT_BYTES:
                            output += "\n[Output truncated for the model]"
                        if status != "0":
                            output += f"\nExit code: {status}"
                            print(color(f"\nCommand failed (exit code {status}).", "31"))
                        return output or "(No output; command succeeded.)", interrupted
                    display(bytes(pending[:start]))
                    del pending[:start]
                else:
                    keep = max(
                        (
                            size
                            for size in range(1, min(len(pending), len(marker) - 1) + 1)
                            if marker.startswith(pending[-size:])
                        ),
                        default=0,
                    )
                    if len(pending) > keep:
                        end = len(pending) - keep
                        display(bytes(pending[:end]))
                        del pending[:end]
        finally:
            sys.stdout.write(decoder.decode(b"", final=True))
            sys.stdout.flush()
            if stdin_fd is not None and original_terminal is not None:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, original_terminal)


def run_bash(command: str, terminal: BashTerminal) -> tuple[str, bool]:
    print(f"\n{color('Command:', '33')} {command}")
    while True:
        answer = input("Run this command? [Y/n] ").strip().lower()
        if answer in ("", "y", "yes"):
            return terminal.run(command)
        if answer in ("n", "no"):
            return "Command denied by the user; it was not run.", False
        print("Please enter Y or n.")


def ask_user(question: str, options: list[str]) -> str:
    print(f"\n{color('Question:', '35')} {question}")
    for index, option in enumerate(options, 1):
        print(f"  {index}: {option}")
    answer = input("Your answer (Enter to skip): ").strip()
    if not answer:
        return "The user skipped this question."
    if answer.isdecimal() and 1 <= int(answer) <= len(options):
        return f"User selected {answer}: {options[int(answer) - 1]}"
    return f"User answered: {answer}"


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
    print("Press Ctrl+C to stop the current response or command and return to chat.")
    terminal = BashTerminal(directory)
    try:
        while True:
            try:
                user_input = input(f"\n{color('You:', '36')} ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print("\nCancelled.")
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            if not user_input:
                continue

            messages.append(Message(role="user", content=user_input))
            try:
                while True:
                    print(color("\nThinking... (Ctrl+C to stop)", "90"), flush=True)
                    response = chat(model=MODEL, messages=messages, tools=TOOLS, think=False)
                    messages.append(response.message)
                    if response.message.content:
                        print(f"\n{color('Assistant:', '32')} {response.message.content}")
                    if not response.message.tool_calls:
                        break

                    interrupted = False
                    for call in response.message.tool_calls:
                        args = call.function.arguments
                        try:
                            if interrupted:
                                result = "Cancelled by the user."
                            elif call.function.name == "run_bash":
                                command = args.get("command")
                                if not isinstance(command, str) or not command.strip():
                                    result = "Error: command must be a non-empty string."
                                else:
                                    result, interrupted = run_bash(command, terminal)
                            elif call.function.name == "ask_user":
                                question = args.get("question")
                                options = args.get("options", [])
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
    finally:
        terminal.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")  # type: ignore
    main()

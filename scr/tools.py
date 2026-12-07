import re
import shlex
from pathlib import Path

from .terminal import BashTerminal, color


INTERACTIVE_EDITORS = {"nano", "vi", "vim", "nvim", "emacs"}
DIRECT_EDITOR = re.compile(
    r"^\s*(?:(?:sudo|command)\s+)?(?:[^\s;|&]*/)?"
    r"(?:nano|vi|vim|nvim|emacs)(?=\s|$|[;&|])"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a command in the persistent Bash terminal.",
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


class UserInputInterrupted(Exception):
    pass


def read_user_input(prompt: str) -> str:
    try:
        return input(prompt)
    except KeyboardInterrupt as error:
        raise UserInputInterrupted from error


def launches_interactive_editor(command: str) -> bool:
    if "\n" in command:
        lines = command.splitlines()
        if "<<" in command:
            return launches_interactive_editor(lines[0])
        return any(launches_interactive_editor(line) for line in lines)
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return bool(DIRECT_EDITOR.match(command))

    expect_command = True
    wrapper = ""
    skip_option_value = False
    for token in tokens:
        if token in (";", "&&", "||", "|", "&", "(", ")"):
            expect_command, wrapper, skip_option_value = True, "", False
        elif expect_command:
            if skip_option_value:
                skip_option_value = False
            elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", token):
                continue
            elif token in ("sudo", "command", "env"):
                wrapper = token
            elif wrapper == "sudo" and token in ("-u", "-g", "-h", "-p", "-C", "-T"):
                skip_option_value = True
            elif wrapper and token.startswith("-"):
                if wrapper == "command" and token in ("-v", "-V"):
                    expect_command = False
            else:
                if Path(token).name in INTERACTIVE_EDITORS:
                    return True
                expect_command = False
    return False


def run_bash(
    command: str, terminal: BashTerminal, auto_approve: bool = False
) -> tuple[str, bool]:
    if launches_interactive_editor(command):
        message = "Interactive editors are not supported. Edit the file non-interactively."
        print(color(message, "31"))
        return message, False
    print(f"\n{color('Command:', '33')} {command}")
    if auto_approve:
        return terminal.run(command)
    while True:
        answer = read_user_input("Run this command? [Y/n] ").strip().lower()
        if answer in ("", "y", "yes"):
            return terminal.run(command)
        if answer in ("n", "no"):
            return "Command denied by the user; it was not run.", False
        print("Please enter Y or n.")


def ask_user(question: str, options: list[str]) -> str:
    print(f"\n{color('Question:', '35')} {question}")
    for index, option in enumerate(options, 1):
        print(f"  {index}: {option}")
    answer = read_user_input("Your answer (Enter to skip): ").strip()
    if not answer:
        return "The user skipped this question."
    if answer.isdecimal() and 1 <= int(answer) <= len(options):
        return f"User selected {answer}: {options[int(answer) - 1]}"
    return f"User answered: {answer}"

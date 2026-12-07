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


MAX_OUTPUT_BYTES = 16_000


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

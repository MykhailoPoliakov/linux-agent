import contextlib
import io
import os
import pty
import select
import signal
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ollama import Message

import main


class AgentTests(unittest.TestCase):
    def test_persistent_terminal_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            terminal = main.BashTerminal(Path(directory))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    terminal.run("cd /; export AGENT_TEST=works")
                    result, _ = terminal.run('printf "%s:" "$AGENT_TEST"; pwd')
                    failure, _ = terminal.run("exit_status_test=1; false")
                    prompt_change, _ = terminal.run("PROMPT_COMMAND='printf ignored'")
                self.assertEqual(result.replace("\r", ""), "works:/\n")
                self.assertIn("Exit code: 1", failure)
                self.assertEqual(prompt_change, "(No output; command succeeded.)")
            finally:
                terminal.close()

    def test_command_confirmation(self):
        terminal = unittest.mock.Mock()
        terminal.run.return_value = ("done", False)
        with patch("builtins.input", return_value=""):
            self.assertEqual(main.run_bash("pwd", terminal), ("done", False))
        with patch("builtins.input", return_value="n"):
            self.assertIn("denied", main.run_bash("pwd", terminal)[0])
        terminal.run.assert_called_once_with("pwd")

    def test_question_choices_custom_answer_and_skip(self):
        for answer, expected in [
            ("2", "User selected 2: second"),
            ("my answer", "User answered: my answer"),
            ("", "The user skipped this question."),
        ]:
            with self.subTest(answer=answer), patch("builtins.input", return_value=answer):
                self.assertEqual(main.ask_user("Pick one", ["first", "second"]), expected)

    def test_more_than_ten_tool_rounds_and_question(self):
        calls = [
            SimpleNamespace(
                function=SimpleNamespace(name="run_bash", arguments={"command": "true"})
            )
        ]
        question = [
            SimpleNamespace(
                function=SimpleNamespace(
                    name="ask_user", arguments={"question": "Pick", "options": ["a", "b"]}
                )
            )
        ]
        replies = [
            SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=calls))
            for _ in range(11)
        ]
        replies += [
            SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=question)),
            SimpleNamespace(message=Message(role="assistant", content="Done")),
        ]
        terminal = unittest.mock.Mock()
        terminal.run.return_value = ("(No output; command succeeded.)", False)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["main.py", directory]),
            patch("builtins.input", side_effect=["work"] + [""] * 11 + ["2", "exit"]),
            patch("main.BashTerminal", return_value=terminal),
            patch("main.chat", side_effect=replies) as chat,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main.main()
            self.assertEqual(chat.call_count, 13)
            self.assertEqual(terminal.run.call_count, 11)
            messages = chat.call_args.kwargs["messages"]
            self.assertTrue(any(message.content == "User selected 2: b" for message in messages))
            terminal.close.assert_called_once()

    def test_ctrl_c_stops_thinking_and_returns_to_chat(self):
        terminal = unittest.mock.Mock()

        def wait_for_interrupt(**kwargs):
            timer = threading.Timer(0.1, os.kill, args=(os.getpid(), signal.SIGINT))
            timer.start()
            try:
                time.sleep(5)
            finally:
                timer.cancel()
                timer.join()

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["main.py", directory]),
            patch("builtins.input", side_effect=["work", "exit"]),
            patch("main.BashTerminal", return_value=terminal),
            patch("main.chat", side_effect=wait_for_interrupt),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            main.main()
            self.assertIn("Cancelled.", output.getvalue())
            terminal.close.assert_called_once()

    def test_terminal_prompt_and_ctrl_c(self):
        pid, fd = pty.fork()
        if pid == 0:
            try:
                terminal = main.BashTerminal(Path.cwd())
                try:
                    result, _ = terminal.run(
                        'printf "prompt> "; read answer; printf "got:%s\\n" "$answer"'
                    )
                    print("INPUT-RESULT", repr(result), flush=True)
                    result, interrupted = terminal.run("printf SLEEP-READY; sleep 30")
                    print("INTERRUPT-RESULT", interrupted, flush=True)
                    result, _ = terminal.run("printf survived")
                    print("AFTER-RESULT", repr(result), flush=True)
                finally:
                    terminal.close()
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)

        output = bytearray()
        reaped = False

        def wait_for(text: bytes) -> None:
            deadline = time.monotonic() + 10
            while text not in output:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                    self.fail(f"Timed out waiting for {text!r}: {bytes(output)!r}")
                output.extend(os.read(fd, 4096))

        try:
            wait_for(b"prompt> ")
            os.write(fd, b"hello\n")
            wait_for(b"SLEEP-READY")
            os.write(fd, b"\x03")
            wait_for(b"AFTER-RESULT")
            _, status = os.waitpid(pid, 0)
            reaped = True
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
            self.assertIn(b"got:hello", output)
            self.assertIn(b"INTERRUPT-RESULT True", output)
            self.assertIn(b"survived", output)
        finally:
            if not reaped:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            os.close(fd)


if __name__ == "__main__":
    unittest.main()

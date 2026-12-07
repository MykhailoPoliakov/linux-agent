import contextlib
import io
import os
import pty
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ollama import Message

from scr import agent as main
from scr import tools


class AgentTests(unittest.TestCase):
    def test_launcher_runs_from_another_directory(self):
        repository = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "agent project"
            target = root / "target directory"
            bin_dir = root / "bin"
            (project / ".venv" / "bin").mkdir(parents=True)
            target.mkdir()
            bin_dir.mkdir()
            shutil.copy(repository / "agent.sh", project / "agent.sh")
            shutil.copy(repository / "main.py", project / "main.py")
            shutil.copytree(
                repository / "scr",
                project / "scr",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            python = project / ".venv" / "bin" / "python"
            python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
            python.chmod(0o755)
            ollama = bin_dir / "ollama"
            ollama.write_text("#!/bin/sh\nexit 0\n")
            ollama.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{bin_dir}:{environment['PATH']}"
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            result = subprocess.run(
                ["bash", str(project / "agent.sh"), "-a", "."],
                cwd=target,
                env=environment,
                input="exit\n",
                text=True,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"Starting directory: {target}", result.stdout)
            self.assertIn("run without approval", result.stdout)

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

    def test_auto_approval_runs_without_a_prompt(self):
        terminal = unittest.mock.Mock()
        terminal.run.return_value = ("done", False)
        with (
            patch("builtins.input") as prompt,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(
                main.run_bash("pwd", terminal, auto_approve=True), ("done", False)
            )
            result, _ = main.run_bash("nano calc.py", terminal, auto_approve=True)
        self.assertIn("Command: pwd", output.getvalue())
        self.assertIn("non-interactively", result)
        prompt.assert_not_called()
        terminal.run.assert_called_once_with("pwd")

    def test_auto_approval_preserves_question_prompts(self):
        command = SimpleNamespace(
            function=SimpleNamespace(name="run_bash", arguments={"command": "pwd"})
        )
        question = SimpleNamespace(
            function=SimpleNamespace(
                name="ask_user", arguments={"question": "Pick", "options": ["a", "b"]}
            )
        )
        for flag_first in (True, False):
            replies = [
                SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[command])),
                SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[question])),
                SimpleNamespace(message=Message(role="assistant", content="Done")),
                SimpleNamespace(
                    message=Message(role="assistant", content='{"complete":true,"reason":"Done"}')
                ),
            ]
            terminal = unittest.mock.Mock()
            terminal.run.return_value = ("done", False)
            with tempfile.TemporaryDirectory() as directory:
                args = ["main.py", "-a", directory] if flag_first else ["main.py", directory, "-a"]
                with (
                    self.subTest(flag_first=flag_first),
                    patch("sys.argv", args),
                    patch("builtins.input", side_effect=["work", "2", "exit"]) as prompt,
                    patch("scr.agent.BashTerminal", return_value=terminal),
                    patch("scr.agent.chat", side_effect=replies) as chat,
                    contextlib.redirect_stdout(io.StringIO()) as output,
                ):
                    main.main()
                    terminal.run.assert_called_once_with("pwd")
                    self.assertEqual(prompt.call_count, 3)
                    self.assertIn("Question: Pick", output.getvalue())
                    self.assertIn("run without approval", output.getvalue())
                    messages = chat.call_args_list[0].kwargs["messages"]
                    self.assertIn("commands run without approval", messages[0].content)
                    self.assertTrue(
                        any(message.content == "User selected 2: b" for message in messages)
                    )

    def test_interactive_editors_are_not_launched(self):
        terminal = unittest.mock.Mock()
        with patch("builtins.input") as prompt, contextlib.redirect_stdout(io.StringIO()):
            for command in (
                "nano calc.py",
                "sudo vim calc.py",
                "/usr/bin/nano calc.py",
                "touch calc.py && nano calc.py",
                "touch calc.py\nnano calc.py",
                "sudo -u anon nano calc.py",
            ):
                result, interrupted = main.run_bash(command, terminal)
                self.assertIn("non-interactively", result)
                self.assertFalse(interrupted)
        prompt.assert_not_called()
        terminal.run.assert_not_called()
        self.assertFalse(tools.launches_interactive_editor("echo 'nano is an editor'"))
        self.assertFalse(tools.launches_interactive_editor("command -v nano"))
        self.assertFalse(
            tools.launches_interactive_editor("cat > calc.py <<'EOF'\nprint('nano')\nEOF")
        )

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
            SimpleNamespace(message=Message(role="assistant", content='{"complete":true,"reason":"Done"}')),
        ]
        terminal = unittest.mock.Mock()
        terminal.run.return_value = ("(No output; command succeeded.)", False)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["main.py", directory]),
            patch("builtins.input", side_effect=["work"] + [""] * 11 + ["2", "exit"]),
            patch("scr.agent.BashTerminal", return_value=terminal),
            patch("scr.agent.chat", side_effect=replies) as chat,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main.main()
            self.assertEqual(chat.call_count, 14)
            self.assertEqual(terminal.run.call_count, 11)
            messages = chat.call_args.kwargs["messages"]
            self.assertTrue(any(message.content == "User selected 2: b" for message in messages))
            system_message = chat.call_args_list[0].kwargs["messages"][0]
            self.assertIn("Each command requires user approval", system_message.content)
            terminal.close.assert_called_once()

    def test_incomplete_file_makes_agent_continue(self):
        def tool_call(command):
            return SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="run_bash", arguments={"command": command}
                            )
                        )
                    ],
                )
            )

        replies = [
            tool_call("touch calc.py"),
            SimpleNamespace(message=Message(role="assistant", content="Created calc.py.")),
            SimpleNamespace(
                message=Message(
                    role="assistant",
                    content='{"complete":false,"reason":"Implement and test the calculator."}',
                )
            ),
            tool_call("printf calculator > calc.py"),
            SimpleNamespace(message=Message(role="assistant", content="Calculator implemented.")),
            SimpleNamespace(
                message=Message(role="assistant", content='{"complete":true,"reason":"Done."}')
            ),
        ]
        terminal = unittest.mock.Mock()
        terminal.run.return_value = ("(No output; command succeeded.)", False)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["main.py", directory]),
            patch("builtins.input", side_effect=["create calculator", "", "", "exit"]),
            patch("scr.agent.BashTerminal", return_value=terminal),
            patch("scr.agent.chat", side_effect=replies) as chat,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            main.main()
            self.assertEqual(terminal.run.call_count, 2)
            self.assertEqual(chat.call_count, 6)
            self.assertNotIn("Assistant: Created calc.py.", output.getvalue())
            self.assertIn("More work needed: Implement and test", output.getvalue())
            self.assertIn("Assistant: Calculator implemented.", output.getvalue())

    def test_invalid_review_does_not_report_completion(self):
        replies = [
            SimpleNamespace(message=Message(role="assistant", content="Done.")),
            SimpleNamespace(message=Message(role="assistant", content="not json")),
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["main.py", directory]),
            patch("builtins.input", side_effect=["work", "exit"]),
            patch("scr.agent.BashTerminal"),
            patch("scr.agent.chat", side_effect=replies),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            main.main()
            self.assertNotIn("Assistant: Done.", output.getvalue())
            self.assertIn("response was not verified", errors.getvalue())

    def test_denial_stops_without_claiming_success(self):
        tool = SimpleNamespace(
            function=SimpleNamespace(name="run_bash", arguments={"command": "touch calc.py"})
        )
        replies = [
            SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool])),
            SimpleNamespace(message=Message(role="assistant", content="Created calc.py.")),
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("sys.argv", ["main.py", directory]),
            patch("builtins.input", side_effect=["create calculator", "n", "exit"]),
            patch("scr.agent.BashTerminal") as terminal,
            patch("scr.agent.chat", side_effect=replies) as chat,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            main.main()
            self.assertEqual(chat.call_count, 2)
            terminal.return_value.run.assert_not_called()
            self.assertNotIn("Created calc.py.", output.getvalue())
            self.assertIn("task may be incomplete", output.getvalue())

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
            patch("builtins.input", side_effect=["work", "exit"]) as prompt,
            patch("scr.agent.BashTerminal", return_value=terminal),
            patch("scr.agent.chat", side_effect=wait_for_interrupt),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            main.main()
            self.assertIn("Cancelled.", output.getvalue())
            self.assertEqual(prompt.call_count, 2)
            terminal.close.assert_called_once()

    def test_ctrl_c_at_user_prompts_exits(self):
        cases = [
            ("chat", None, [KeyboardInterrupt(), "exit"], 1),
            (
                "approval",
                SimpleNamespace(
                    function=SimpleNamespace(name="run_bash", arguments={"command": "pwd"})
                ),
                ["work", KeyboardInterrupt(), "exit"],
                2,
            ),
            (
                "question",
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="ask_user", arguments={"question": "Pick", "options": ["a"]}
                    )
                ),
                ["work", KeyboardInterrupt(), "exit"],
                2,
            ),
        ]
        for label, tool, answers, expected_calls in cases:
            response = SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[tool] if tool else None)
            )
            terminal = unittest.mock.Mock()
            with (
                self.subTest(prompt=label),
                tempfile.TemporaryDirectory() as directory,
                patch("sys.argv", ["main.py", directory]),
                patch("builtins.input", side_effect=answers) as prompt,
                patch("scr.agent.BashTerminal", return_value=terminal),
                patch("scr.agent.chat", return_value=response),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                main.main()
                self.assertEqual(prompt.call_count, expected_calls)
                self.assertIn("Stopped.", output.getvalue())
                terminal.run.assert_not_called()
                terminal.close.assert_called_once()

    def test_ctrl_c_at_chat_exits_in_a_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            pid, fd = pty.fork()
            if pid == 0:
                os.execv(
                    sys.executable,
                    [sys.executable, str(Path(__file__).resolve().parent / "main.py"), directory],
                )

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
                wait_for(b"You:")
                os.write(fd, b"\x03")
                wait_for(b"Stopped.")
                _, status = os.waitpid(pid, 0)
                reaped = True
                self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                self.assertEqual(output.count(b"You:"), 1)
            finally:
                if not reaped:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                os.close(fd)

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
                    result, interrupted = terminal.run(
                        "bash -c 'printf SLEEP-READY; exec sleep 30'"
                    )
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

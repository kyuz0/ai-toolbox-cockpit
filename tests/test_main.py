import contextlib
import io
import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch

from ai_toolbox_cockpit.main import cli_main
from ai_toolbox_cockpit.updates import RELAUNCH_AFTER_UPDATE, installed_version


class MainTests(TestCase):
    def test_successful_application_update_relaunches_current_environment(self) -> None:
        with (
            patch("ai_toolbox_cockpit.app.AiToolboxCockpitApp") as app_class,
            patch("ai_toolbox_cockpit.main.os.execv") as execv,
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdout.isatty", return_value=True),
        ):
            app_class.return_value.run.return_value = RELAUNCH_AFTER_UPDATE

            cli_main([])

        execv.assert_called_once_with(
            sys.executable,
            [sys.executable, "-m", "ai_toolbox_cockpit.main"],
        )

    def test_normal_exit_does_not_relaunch(self) -> None:
        with (
            patch("ai_toolbox_cockpit.app.AiToolboxCockpitApp") as app_class,
            patch("ai_toolbox_cockpit.main.os.execv") as execv,
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdout.isatty", return_value=True),
        ):
            app_class.return_value.run.return_value = None

            cli_main([])

        execv.assert_not_called()

    def run_piped_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        # Exercise piped input/output with stdin at EOF, as in remote checks.
        return subprocess.run(
            [sys.executable, "-m", "ai_toolbox_cockpit.main", *args],
            input="",
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_piped_version_prints_installed_metadata_and_exits(self) -> None:
        result = self.run_piped_cli("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"ai-toolbox-cockpit {installed_version()}\n")
        self.assertEqual(result.stderr, "")

    def test_piped_help_exits(self) -> None:
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                result = self.run_piped_cli(flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--version", result.stdout)
                self.assertEqual(result.stderr, "")

    def test_piped_unknown_argument_is_rejected(self) -> None:
        result = self.run_piped_cli("--not-an-option")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments: --not-an-option", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_piped_interactive_launch_is_rejected(self) -> None:
        result = self.run_piped_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires an interactive terminal", result.stderr)

    def test_redirecting_either_terminal_stream_is_rejected(self) -> None:
        for stdin_tty, stdout_tty in ((False, True), (True, False)):
            with (
                self.subTest(stdin_tty=stdin_tty, stdout_tty=stdout_tty),
                patch("sys.stdin.isatty", return_value=stdin_tty),
                patch("sys.stdout.isatty", return_value=stdout_tty),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli_main([])
            self.assertEqual(error.exception.code, 2)

    def test_noninteractive_commands_do_not_import_ui(self) -> None:
        code = """
import runpy
import sys
try:
    runpy.run_module('ai_toolbox_cockpit.main', run_name='__main__')
except SystemExit:
    assert 'ai_toolbox_cockpit.app' not in sys.modules
    assert 'textual' not in sys.modules
    raise
"""
        for args, expected in ((["--version"], 0), (["--help"], 0), (["--bad"], 2), ([], 2)):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, "-c", code, *args],
                    input="", capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(result.returncode, expected, result.stderr)

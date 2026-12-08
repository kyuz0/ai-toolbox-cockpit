import argparse
import os
import sys

from .updates import RELAUNCH_AFTER_UPDATE, installed_version


def cli_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ai-toolbox-cockpit",
        description="Manage local AI toolboxes, models, and servers.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {installed_version()}"
    )
    parser.parse_args(argv)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("Cockpit requires an interactive terminal.")

    from .app import AiToolboxCockpitApp

    result = AiToolboxCockpitApp().run()
    if result == RELAUNCH_AFTER_UPDATE:
        os.execv(
            sys.executable,
            [sys.executable, "-m", "ai_toolbox_cockpit.main"],
        )


if __name__ == "__main__":
    cli_main()

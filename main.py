import sys

from scr.agent import main


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")  # type: ignore
    main()

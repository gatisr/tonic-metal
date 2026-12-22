"""Launcher of every Python child the app starts (venv, pip, clone.py): it ends when the app does.

Usage: launch.py -m <module> [args...] | launch.py <script.py> [args...]
A watch thread exits the process as soon as the parent changes (the app was quit or killed), so
no `pip install` outlives the server and keeps writing into a venv the next attempt rebuilds.
"""
import os
import runpy
import sys
import threading
import time

PARENT_POLL_SECONDS = 0.25
MODULE_FLAG = "-m"


def watch_parent():
    parent = os.getppid()
    while os.getppid() == parent and parent != 1:
        time.sleep(PARENT_POLL_SECONDS)
    os._exit(0)  # not exit(): never wait for the work in progress


def main(argv):
    threading.Thread(target=watch_parent, daemon=True).start()
    if argv[0] == MODULE_FLAG:
        sys.argv = argv[1:]
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = argv
        runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: launch.py -m <module> [args...] | <script.py> [args...]")
    main(sys.argv[1:])

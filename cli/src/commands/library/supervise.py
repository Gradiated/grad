"""Keep the CLI's input pipe open as a lifetime signal, even through uv."""

import _thread
import io
import os
import runpy
import signal
import sys
import threading
import time


def watch_cli():
    # An unbuffered read avoids holding Python's stdin lock at interpreter exit.
    if not os.read(0, 1):
        # Unwind the trainer and sampler context managers on the main thread.
        if os.name == "posix":
            os.kill(os.getpid(), signal.SIGINT)
        else:
            _thread.interrupt_main()
        time.sleep(30)
        os._exit(130)


# Present the same one-document stdin to existing and edited paper drivers.
sys.stdin = io.StringIO(sys.stdin.readline())
threading.Thread(target=watch_cli, daemon=True).start()

# Paper drivers are editable files. The isolated benchmark is appended inline.
if len(sys.argv) > 1:
    sys.argv.pop(0)
    os.environ["GRAD_PAPER_DRIVER"] = "1"
    runpy.run_path(sys.argv[0], run_name="__main__")

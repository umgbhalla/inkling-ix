"""Block until the observed lease directory goes away, or the retry is due."""

import os
import select
import sys
from contextlib import closing


def wait(path, timeout):
    fd = os.open(path, os.O_EVTONLY)
    try:
        with closing(select.kqueue()) as events:
            change = select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                                   flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                   fflags=select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME)
            events.control([change], 0, 0)
            # A release or replacement between open and registration cannot be missed.
            if os.path.samestat(os.fstat(fd), os.stat(path)):
                events.control([], 1, timeout)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        wait(sys.argv[1], float(sys.argv[2]))
    except FileNotFoundError:
        pass  # Released before the watch was ready.
    except (AttributeError, OSError):
        sys.exit(1)  # Let ixprobe use its timed retry.

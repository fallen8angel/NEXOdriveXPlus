"""Minimal SSH-side relay after exec. Inherit only the heartbeat writer.

Invoked as an isolated script without site packages. Never start a service,
load the model, change a unit or authorize any operation from this process.
"""
import os
import select
import sys
import time


def relay(parent, child, writer):
  poll = select.poll()
  poll.register(0, select.POLLHUP | select.POLLERR)
  os.set_blocking(writer, False)
  try:
    while parent != 1 and os.getppid() == parent and not poll.poll(0):
      pid, status = os.waitpid(child, os.WNOHANG)
      if pid:
        return os.waitstatus_to_exitcode(status)
      os.write(2, b'.')
      os.write(writer, b'%d\n' % time.monotonic_ns())
      if poll.poll(1000):
        break
  except (BrokenPipeError, BlockingIOError):
    pass
  finally:
    os.close(writer)
  # EOF makes the supervisor abort and restore even if the caller disappears.
  os.waitpid(child, 0)
  return 1


if __name__ == '__main__':
  sys.exit(relay(*(int(value) for value in sys.argv[1:])))

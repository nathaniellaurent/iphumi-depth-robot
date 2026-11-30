"""Work around a busy loop in portal 3.7.3's client, which the console and the camera stream use to reach the bridge.

portal's ClientSocket loop skips its 0.2 s poll() while it has something to send ("writing"). When the wake-up
signal for a message arrives after that message has already gone out, the loop sets writing with nothing left to
send and never clears it, so it spins without sleeping until the next message. Polling the bridge 20 times a
second hits this almost every time: about three quarters of a CPU core per client, doing nothing.

``apply()`` swaps in a copy of that loop with one change (marked FIX): an empty send queue clears writing. Only for
portal 3.7.3, the version the copy was taken from; any other version is left alone.
"""

# _loop below is a modified copy of portal's ClientSocket._loop (https://github.com/danijar/portal), used under
# portal's MIT licence:
#
# Copyright 2023 Danijar Hafner
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import os
import select

import portal
from portal import buffers, client_socket

FIXED_VERSIONS = ("3.7.3",)
_applied = False


def _loop(self):  # portal 3.7.3's ClientSocket._loop, with one change marked FIX
    recvbuf = buffers.RecvBuffer(maxsize=self.options.max_msg_size)
    sock = None
    poll = select.poll()
    poll.register(self.get_signal, select.POLLIN)
    isconn = False  # Local mirror of self.isconn without the lock.
    writing = False

    while self.running or (self.sendq and isconn):

        if not isconn:
            if not self.options.autoconn and not self.wantconn.wait(timeout=0.2):
                continue
            sock = self._connect()
            if not sock:
                break
            poll.register(sock, select.POLLIN)
            self.isconn.set()
            isconn = True
            if not self.options.autoconn:
                self.wantconn.clear()
            [x() for x in self.callbacks_conn]

        try:

            if not writing:
                fds = [fd for fd, _ in poll.poll(0.2)]
                if self.get_signal in fds:
                    writing = True
                    os.read(self.get_signal, 1)

            try:
                recvbuf.recv(sock)
                if recvbuf.done():
                    if self.recvq.qsize() > self.options.max_recv_queue:
                        raise RuntimeError('Too many incoming messages enqueued')
                    msg = recvbuf.result()
                    self.recvq.put(msg)
                    [x(msg) for x in self.callbacks_recv]
                    recvbuf = buffers.RecvBuffer(maxsize=self.options.max_msg_size)
            except BlockingIOError:
                pass

            if self.sendq:
                try:
                    self.sendq[0].send(sock)
                    if self.sendq[0].done():
                        self.sendq.popleft()
                        if not self.sendq:
                            writing = False
                except BlockingIOError:
                    pass
                except ConnectionResetError:
                    # The server is gone but we may have buffered messages left to
                    # read, so we keep the socket open until recv() fails.
                    pass
            else:
                # FIX (yam): the wake-up signal can arrive after its message was already sent. With nothing left to
                # send, go back to waiting in poll() instead of looping flat out (3.7.3 kept writing=True and spun).
                writing = False

        except OSError as e:
            detail = f'{type(e).__name__}'
            detail = f'{detail}: {e}' if str(e) else detail
            self._log(f'Connection to server lost ({detail})')
            self.isconn.clear()
            isconn = False
            poll.unregister(sock)
            sock.close()
            # Clear message queue on disconnect. There is no meaningful concept of
            # sucessful delivery of a message at this level. For example, the
            # server could receive the message but then go down immediately after,
            # without doing anything meaningful with the message. Resending can be
            # done based on response messages at a higher level.
            self.sendq.clear()
            recvbuf = buffers.RecvBuffer(maxsize=self.options.max_msg_size)
            [x() for x in self.callbacks_disc]
            continue

    if sock:
        sock.close()


def apply() -> bool:
    """Patch portal's client loop (once). True if the fix is in place."""
    global _applied
    if _applied:
        return True
    if getattr(portal, "__version__", None) not in FIXED_VERSIONS:
        return False
    client_socket.ClientSocket._loop = _loop
    _applied = True
    return True

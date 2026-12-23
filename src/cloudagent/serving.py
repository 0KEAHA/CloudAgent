from __future__ import annotations

import socket
import threading
import time

import uvicorn


class ThreadServer:
    """An adapter-owned HTTP listener. Tests/demo use port=0 to avoid collisions."""

    def __init__(self, app, host="127.0.0.1", port=0, *, ssl_certfile=None, ssl_keyfile=None):
        self.socket = socket.socket()
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.socket.bind((host, port))
            # Reserve the port before returning it to a concurrent adapter.
            # SO_REUSEADDR alone permits two binds before either starts listening.
            self.socket.listen(128)
        except BaseException:
            self.socket.close()
            raise
        self.port = self.socket.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host=host, port=self.port, log_level="warning",
                                                   ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True)
        self.closed = False

    def __enter__(self):
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                self.close()
                raise RuntimeError("HTTP adapter failed to start")
            time.sleep(0.01)
        return self

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.server.should_exit = True
        self.thread.join(timeout=10)
        self.socket.close()
        if self.thread.is_alive():
            raise RuntimeError("HTTP adapter did not shut down")

    def __exit__(self, *exc):
        self.close()

import pytest
from fastapi import FastAPI

from cloudagent.serving import ThreadServer


def test_bridge_port_is_reserved_before_server_thread_starts():
    first = ThreadServer(FastAPI())
    try:
        with pytest.raises(OSError):
            second = ThreadServer(FastAPI(), port=first.port)
            second.socket.close()
    finally:
        first.socket.close()

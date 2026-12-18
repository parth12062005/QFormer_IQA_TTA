#!/home/ovais/.local/share/uv/tools/google-colab-cli/bin/python
"""
High-throughput OpenSSH ProxyCommand WebSocket bridge for google-colab-cli
using 256 KB binary read chunks (32x larger than default 8 KB) for fast dataset uploads.
"""

import os
import sys
import threading
import websocket
from colab_cli.common import state, setup_logging
from colab_cli.commands.ssh import _resolve_pubkey, _connect_websocket, _build_ws_url, _close_quietly, _DATA_OPCODES

CHUNK_SIZE = 262144  # 256 KB


def main():
    sess_name = sys.argv[1]
    identity = sys.argv[2]
    setup_logging(False)
    s = state.get_session(sess_name)
    pubkey = _resolve_pubkey(identity)
    ws = _connect_websocket(_build_ws_url(s), pubkey)

    stdin_fd = sys.stdin.buffer.fileno()

    def stdin_to_ws():
        try:
            while True:
                data = os.read(stdin_fd, CHUNK_SIZE)
                if not data:
                    break
                ws.send_binary(data)
        except (OSError, websocket.WebSocketException):
            pass
        finally:
            _close_quietly(ws)

    threading.Thread(target=stdin_to_ws, daemon=True).start()

    try:
        while True:
            opcode, frame = ws.recv_data(control_frame=True)
            if opcode == websocket.ABNF.OPCODE_CLOSE:
                break
            if opcode not in _DATA_OPCODES:
                continue
            if isinstance(frame, str):
                frame = frame.encode("utf-8")
            sys.stdout.buffer.write(frame)
            sys.stdout.buffer.flush()
    except (websocket.WebSocketException, OSError):
        pass
    finally:
        _close_quietly(ws)


if __name__ == "__main__":
    main()

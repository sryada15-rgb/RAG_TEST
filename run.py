import os
import socket

import uvicorn


def resolve_port(preferred_port: int = 8000) -> int:
    port = preferred_port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                port += 1


if __name__ == "__main__":
    port = int(os.getenv("PORT", str(resolve_port(8000))))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)

"""Start the workspace and open its single entry point in a browser."""
from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Finance Lab")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Le port doit être compris entre 1 et 65535.")

    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    import uvicorn

    url = f"http://127.0.0.1:{args.port}"
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", args.port))
            listener.listen()
        except OSError as error:
            print(f"Impossible d’écouter sur {url} ({error}).")
            return 1
        server = uvicorn.Server(uvicorn.Config(
            "workspace_server:create_app", factory=True, host="127.0.0.1", port=args.port,
        ))

        def open_workspace() -> None:
            while not server.started and not server.should_exit:
                time.sleep(.1)
            if server.started and not server.should_exit:
                webbrowser.open(url)

        if not args.no_browser:
            threading.Thread(target=open_workspace, daemon=True).start()
        print(f"Finance Lab · {url}", flush=True)
        server.run(sockets=[listener])
    return 0 if server.started else 1


if __name__ == "__main__":
    raise SystemExit(main())

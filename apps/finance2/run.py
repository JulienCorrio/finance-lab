"""Run the local FastAPI application with Uvicorn."""

import errno
import os
import socket
import sys

import uvicorn


def main() -> int:
    raw_port = os.environ.get("PORT", "8001")
    try:
        port = int(raw_port)
        if not 1 <= port <= 65535:
            raise ValueError(raw_port)
    except ValueError:
        print("Le port doit être un entier entre 1 et 65535.")
        return 1
    host = os.environ.get("HOST", "127.0.0.1")
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(probe, "setsockopt"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(f"Impossible de démarrer QuantBacktest Pro : le port {port} est déjà utilisé.")
        else:
            print(f"Impossible d’écouter sur {host}:{port} ({exc}).")
        return 1
    finally:
        probe.close()

    print("Démarrage de QuantBacktest Pro")
    print(f"Interface Web : http://localhost:{port}")
    print(f"Documentation API : http://localhost:{port}/docs")
    try:
        uvicorn.run("backend.server:app", host=host, port=port, reload=False)
    except OSError as exc:
        if exc.errno in {48, 98, 10048}:
            print(f"Impossible de démarrer QuantBacktest Pro : le port {port} est déjà utilisé.")
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())

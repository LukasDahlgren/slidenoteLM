"""Start FastAPI for the Electron desktop session."""

import hmac
import os
import socket
import sys
import threading
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse


class DesktopServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print("SLIDENOTELM_READY", flush=True)


def main() -> None:
    token = os.environ.pop("SLIDENOTELM_DESKTOP_TOKEN")
    port = int(os.environ["SLIDENOTELM_DESKTOP_PORT"])
    profile = Path(os.environ["SLIDENOTELM_DESKTOP_PROFILE"])
    frontend = Path(os.environ["SLIDENOTELM_DESKTOP_FRONTEND"])
    if not (frontend / "index.html").is_file():
        raise RuntimeError("The desktop frontend is missing. Run npm run build:frontend.")

    with socket.socket() as listener:
        if sys.platform == "win32":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()

        os.environ.update(
            DATA_DIR=str(profile / "data"),
            SQLITE_DB_PATH=str(profile / "data" / "slidenotelm.db"),
            FRONTEND_ORIGIN=f"http://127.0.0.1:{port}",
        )
        load_dotenv(profile / ".env")
        from backend.app.main import app, create_app

        desktop_app = create_app(settings=app.state.settings, frontend_dist_dir=frontend)

        async def authenticated_app(scope, receive, send):
            if scope["type"] == "http":
                supplied = Headers(scope=scope).get("x-slidenotelm-desktop", "")
                if not hmac.compare_digest(supplied.encode(), token.encode()):
                    await PlainTextResponse("Forbidden", status_code=403)(scope, receive, send)
                    return
            await desktop_app(scope, receive, send)

        server = DesktopServer(uvicorn.Config(
            authenticated_app, host="127.0.0.1", port=port, loop="asyncio",
            http="h11", ws="none", lifespan="on", proxy_headers=False,
            access_log=False, timeout_graceful_shutdown=5,
        ))

        def watch_parent() -> None:
            sys.stdin.buffer.read()
            server.should_exit = True

        threading.Thread(target=watch_parent, daemon=True).start()
        server.run(sockets=[listener])


if __name__ == "__main__":
    main()

"""Convenience launcher for the Annual Report Knowledge Engine web server."""

import uvicorn

from app.config import Settings

if __name__ == "__main__":
    cfg = Settings.from_env()
    uvicorn.run("app.web.server:app", host=cfg.host, port=cfg.port, reload=False)

"""アプリケーションエントリーポイント。"""

from __future__ import annotations

import uvicorn

from src.core.config import get_settings


def main() -> None:
    """uvicornサーバーを起動する。"""
    settings = get_settings()
    uvicorn.run(
        "src.api.app:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.is_development,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()

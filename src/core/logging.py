"""構造化ログ設定。

structlogを用いてJSON形式の構造化ログを提供する。
開発環境ではカラー付きコンソール出力、本番環境ではJSON出力を使い分ける。
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog


def setup_logging(log_level: str = "INFO", *, is_development: bool = True) -> None:
    """アプリケーション全体のログ設定を初期化する。

    Args:
        log_level: ログレベル文字列 (DEBUG, INFO, WARNING, ERROR, CRITICAL)。
        is_development: 開発環境の場合True。コンソール出力が切り替わる。
    """
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if is_development:
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer()
    else:
        renderer = structlog.processors.JSONRenderer(ensure_ascii=False)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # 外部ライブラリのログレベルを抑制
    for name in ("httpx", "httpcore", "uvicorn.access", "chromadb"):
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str = __name__) -> Any:
    """名前付きstructlogロガーを取得する。

    Args:
        name: ロガー名。通常は __name__ を渡す。

    Returns:
        structlog BoundLoggerインスタンス。
    """
    return structlog.get_logger(name)

"""DI コンテナのテスト。"""

from __future__ import annotations

import pytest

from src.api.dependencies import ServiceContainer, get_app_settings


class TestServiceContainer:
    """ServiceContainerのテスト。"""

    def setup_method(self) -> None:
        ServiceContainer.reset()

    def teardown_method(self) -> None:
        ServiceContainer.reset()

    def test_singleton_pattern(self) -> None:
        """シングルトンパターンの動作を検証する。"""
        c1 = ServiceContainer.get_instance()
        c2 = ServiceContainer.get_instance()
        assert c1 is c2

    def test_reset(self) -> None:
        """リセット後に新しいインスタンスが生成されることを検証する。"""
        c1 = ServiceContainer.get_instance()
        ServiceContainer.reset()
        c2 = ServiceContainer.get_instance()
        assert c1 is not c2

    def test_settings_accessible(self) -> None:
        """設定にアクセスできることを検証する。"""
        c = ServiceContainer.get_instance()
        assert c.settings is not None
        assert c.settings.app_port == 8000


class TestGetAppSettings:
    """get_app_settingsのテスト。"""

    def test_returns_settings(self) -> None:
        get_app_settings.cache_clear()
        settings = get_app_settings()
        assert settings.app_port == 8000

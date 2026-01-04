"""トークンカウンターのテスト。"""

from __future__ import annotations

import pytest

from src.llm.token_counter import TokenCounter


class TestTokenCounter:
    """TokenCounterのテスト。"""

    @pytest.fixture
    def counter(self):
        return TokenCounter()

    def test_count_empty_string(self, counter):
        assert counter.count_tokens("") == 0

    def test_count_english(self, counter):
        result = counter.count_tokens("Hello, world!")
        assert result > 0
        assert isinstance(result, int)

    def test_count_japanese(self, counter):
        result = counter.count_tokens("こんにちは、世界！")
        assert result > 0

    def test_count_messages_tokens(self, counter):
        messages = [
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "Hello!"},
        ]
        result = counter.count_messages_tokens(messages)
        assert result > 0

    def test_truncate_to_token_limit(self, counter):
        long_text = "Hello world. " * 100
        truncated = counter.truncate_to_token_limit(long_text, max_tokens=10)
        assert counter.count_tokens(truncated) <= 10

    def test_truncate_short_text(self, counter):
        text = "Short"
        result = counter.truncate_to_token_limit(text, max_tokens=100)
        assert result == text

    def test_estimate_cost(self, counter):
        cost = counter.estimate_cost(
            prompt_tokens=1000,
            completion_tokens=500,
            prompt_cost_per_1k=0.01,
            completion_cost_per_1k=0.03,
        )
        assert cost == pytest.approx(0.025)

    def test_estimate_cost_zero(self, counter):
        cost = counter.estimate_cost(0, 0)
        assert cost == 0.0

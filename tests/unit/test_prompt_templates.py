"""プロンプトテンプレートのテスト。"""

from __future__ import annotations

import pytest

from src.llm.prompt_templates import PromptTemplate, PromptTemplateManager


class TestPromptTemplate:
    """PromptTemplateのテスト。"""

    def test_create_template(self):
        tmpl = PromptTemplate(
            name="test",
            template="Hello {name}!",
        )
        assert tmpl.name == "test"
        assert tmpl.required_variables == ["name"]

    def test_format(self):
        tmpl = PromptTemplate(name="t", template="{greeting} {name}!")
        result = tmpl.format(greeting="Hi", name="World")
        assert result == "Hi World!"

    def test_format_missing_variable(self):
        tmpl = PromptTemplate(name="t", template="{a} {b}")
        with pytest.raises(KeyError, match="必須変数が不足"):
            tmpl.format(a="only-a")

    def test_validate_success(self):
        tmpl = PromptTemplate(name="t", template="{x} {y}")
        assert tmpl.validate(x="1", y="2") is True

    def test_validate_failure(self):
        tmpl = PromptTemplate(name="t", template="{x} {y}")
        assert tmpl.validate(x="1") is False

    def test_extract_variables(self):
        tmpl = PromptTemplate(
            name="t",
            template="{context}\n{question}\n{history}",
        )
        assert set(tmpl.required_variables) == {"context", "question", "history"}


class TestPromptTemplateManager:
    """PromptTemplateManagerのテスト。"""

    def test_default_templates_registered(self):
        mgr = PromptTemplateManager()
        templates = mgr.list_templates()
        assert "rag_qa" in templates
        assert "rag_qa_with_history" in templates
        assert "summarize" in templates
        assert "system_default" in templates
        assert "hyde" in templates

    def test_get_template(self):
        mgr = PromptTemplateManager()
        tmpl = mgr.get("rag_qa")
        assert "コンテキスト" in tmpl.template
        assert "質問" in tmpl.template

    def test_get_nonexistent(self):
        mgr = PromptTemplateManager()
        with pytest.raises(KeyError, match="見つかりません"):
            mgr.get("nonexistent")

    def test_register_custom(self):
        mgr = PromptTemplateManager()
        custom = PromptTemplate(name="custom", template="Custom: {input}")
        mgr.register(custom)
        assert "custom" in mgr.list_templates()
        assert mgr.get("custom").template == "Custom: {input}"

    def test_remove(self):
        mgr = PromptTemplateManager()
        mgr.remove("rag_qa")
        assert "rag_qa" not in mgr.list_templates()

    def test_format_rag_qa(self):
        mgr = PromptTemplateManager()
        result = mgr.get("rag_qa").format(
            context="ドキュメント情報",
            question="質問内容",
        )
        assert "ドキュメント情報" in result
        assert "質問内容" in result

    def test_hyde_template(self):
        mgr = PromptTemplateManager()
        result = mgr.get("hyde").format(question="Pythonのデコレータとは?")
        assert "デコレータ" in result

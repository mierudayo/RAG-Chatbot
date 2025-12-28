"""プロンプトテンプレート管理。

RAGやチャットで使用するプロンプトテンプレートを定義・管理する。
Jinja2ライクな変数展開をサポートする。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PromptTemplate:
    """プロンプトテンプレート。

    ``{variable_name}`` 形式のプレースホルダーを含むテンプレート文字列を保持し、
    format() で変数を展開する。
    """

    name: str
    template: str
    description: str = ""
    required_variables: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.required_variables:
            self.required_variables = self._extract_variables()

    def _extract_variables(self) -> list[str]:
        """テンプレートからプレースホルダー変数名を抽出する。"""
        return re.findall(r"\{(\w+)\}", self.template)

    def format(self, **kwargs: str) -> str:
        """テンプレートに変数を展開する。

        Args:
            **kwargs: テンプレート変数の名前と値。

        Returns:
            変数が展開されたプロンプト文字列。

        Raises:
            KeyError: 必須変数が不足している場合。
        """
        missing = set(self.required_variables) - set(kwargs.keys())
        if missing:
            msg = f"必須変数が不足しています: {missing}"
            raise KeyError(msg)
        return self.template.format(**kwargs)

    def validate(self, **kwargs: str) -> bool:
        """変数がすべて揃っているかを検証する。"""
        return set(self.required_variables).issubset(set(kwargs.keys()))


class PromptTemplateManager:
    """プロンプトテンプレートの一元管理。"""

    def __init__(self) -> None:
        self._templates: dict[str, PromptTemplate] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """デフォルトテンプレートを登録する。"""
        self.register(PromptTemplate(
            name="rag_qa",
            template=(
                "以下のコンテキスト情報を参考にして、ユーザーの質問に回答してください。\n"
                "コンテキストに含まれない情報については、その旨を正直に伝えてください。\n\n"
                "## コンテキスト\n{context}\n\n"
                "## 質問\n{question}\n\n"
                "## 回答"
            ),
            description="RAGを用いた質問応答用テンプレート",
        ))

        self.register(PromptTemplate(
            name="rag_qa_with_history",
            template=(
                "以下のコンテキスト情報と会話履歴を参考にして、質問に回答してください。\n\n"
                "## コンテキスト\n{context}\n\n"
                "## 会話履歴\n{history}\n\n"
                "## 質問\n{question}\n\n"
                "## 回答"
            ),
            description="会話履歴付きRAG質問応答テンプレート",
        ))

        self.register(PromptTemplate(
            name="summarize",
            template=(
                "以下のテキストを要約してください。重要なポイントを箇条書きで示してください。\n\n"
                "## テキスト\n{text}\n\n"
                "## 要約"
            ),
            description="テキスト要約テンプレート",
        ))

        self.register(PromptTemplate(
            name="system_default",
            template=(
                "あなたは親切で知識豊富なAIアシスタントです。\n"
                "ユーザーの質問に対して、正確で分かりやすい回答を提供してください。\n"
                "不明な点がある場合は、推測せずにその旨を伝えてください。"
            ),
            description="デフォルトのシステムプロンプト",
        ))

        self.register(PromptTemplate(
            name="hyde",
            template=(
                "以下の質問に対する仮想的な回答を生成してください。\n"
                "この回答は検索クエリとして使用されるため、\n"
                "関連する用語やフレーズを含めてください。\n\n"
                "質問: {question}\n\n"
                "仮想回答:"
            ),
            description="HyDE (Hypothetical Document Embeddings) 用テンプレート",
        ))

    def register(self, template: PromptTemplate) -> None:
        """テンプレートを登録する。"""
        self._templates[template.name] = template

    def get(self, name: str) -> PromptTemplate:
        """テンプレートを名前で取得する。

        Args:
            name: テンプレート名。

        Returns:
            PromptTemplate オブジェクト。

        Raises:
            KeyError: テンプレートが存在しない場合。
        """
        if name not in self._templates:
            msg = f"テンプレートが見つかりません: {name}"
            raise KeyError(msg)
        return self._templates[name]

    def list_templates(self) -> list[str]:
        """登録済みテンプレート名の一覧を返す。"""
        return list(self._templates.keys())

    def remove(self, name: str) -> None:
        """テンプレートを削除する。"""
        self._templates.pop(name, None)

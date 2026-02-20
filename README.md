# LLM RAG Chatbot

[![CI](https://github.com/miruky/llm-rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/miruky/llm-rag-chatbot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytest](https://img.shields.io/badge/tests-196%20passed-brightgreen?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

> **Retrieval-Augmented Generation (RAG) を活用した、ローカル実行可能なLLMチャットボット。**
> Ollama / HuggingFace / OpenAI互換APIに対応し、ドキュメントを取り込んで質問応答が可能。
> FastAPI + Streamlit + Docker Compose による本格的なフルスタック構成。

## 概要

LLM RAG Chatbot は、**手元の環境で完結するRAGチャットボット**です。

外部クラウド API に依存せず、Ollama や HuggingFace のローカルモデルを用いて動作します。ドキュメントを取り込み、ベクトル検索で関連情報を抽出し、LLM が文脈を踏まえた回答を生成します。

**なぜ作ったのか** — LLM を活用した RAG システムの設計パターンを体系的に学び、クリーンアーキテクチャとテスト駆動で実装するポートフォリオプロジェクトとして開発しました。

## アーキテクチャ

```text
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Streamlit UI   │────▶│  FastAPI      │────▶│  LLM Service    │
│  (チャット画面)  │     │  REST API     │     │  (Ollama/HF/OAI)│
└─────────────────┘     └──────┬───────┘     └─────────────────┘
                               │
                        ┌──────▼───────┐
                        │  RAG Pipeline │
                        │  ┌─────────┐ │
                        │  │Chunker  │ │
                        │  │Retriever│ │
                        │  │Reranker │ │
                        │  │Context  │ │
                        │  │Builder  │ │
                        │  └─────────┘ │
                        └──────┬───────┘
                               │
                ┌──────────────┴──────────────┐
                │                             │
         ┌──────▼──────┐              ┌───────▼──────┐
         │  ChromaDB   │              │    FAISS     │
         │  Vector DB  │              │  Vector DB   │
         └─────────────┘              └──────────────┘
```

## 技術スタック

| カテゴリ | 技術 |
|:--|:--|
| 言語 | Python 3.11+ |
| Web API | FastAPI, Uvicorn, Pydantic v2 |
| LLM | Ollama, HuggingFace Transformers, OpenAI互換API |
| 埋め込み | sentence-transformers (all-MiniLM-L6-v2) |
| ベクトルDB | ChromaDB, FAISS |
| RAG | 再帰的チャンキング, Cross-Encoder リランキング, トークン制限コンテキスト構築 |
| ML評価 | Precision@K, Recall@K, MRR, nDCG, ROUGE-L, コサイン類似度 |
| UI | Streamlit |
| テスト | pytest (196テスト), pytest-asyncio |
| Lint | Ruff |
| 構造化ログ | structlog |
| インフラ | Docker, Docker Compose |
| CI/CD | GitHub Actions |

## プロジェクト構成

```
llm-rag-chatbot/
├── src/
│   ├── api/                  # FastAPI REST API層
│   │   ├── routers/          # エンドポイント (chat, documents, evaluation, health)
│   │   ├── schemas.py        # リクエスト/レスポンススキーマ
│   │   ├── dependencies.py   # DIコンテナ
│   │   ├── middleware.py     # レート制限, リクエストログ
│   │   └── app.py            # アプリケーションファクトリ
│   ├── core/                 # 設定, 例外, ログ
│   ├── llm/                  # LLMクライアント (Ollama, HuggingFace, OpenAI互換)
│   ├── models/               # データモデル (Chat, Document, User)
│   ├── rag/                  # RAGパイプライン (chunker, retriever, reranker, context_builder)
│   ├── repositories/         # データ永続化層
│   ├── services/             # ビジネスロジック層
│   ├── evaluation/           # ML評価 (metrics, evaluator, benchmark)
│   └── vectorstore/          # ベクトルストア (ChromaDB, FAISS)
├── ui/                       # Streamlit UI
│   ├── app.py                # チャットインターフェース
│   └── pages/                # ドキュメント管理, 評価ダッシュボード
├── tests/
│   ├── unit/                 # ユニットテスト (18ファイル)
│   └── integration/          # 統合テスト (APIエンドポイント)
├── Dockerfile                # マルチステージビルド
├── docker-compose.yml        # API + UI + Ollama
└── .github/workflows/        # CI/CD (lint, test, docker build)
```

## API リファレンス

### チャット

| メソッド | エンドポイント | 説明 |
|:--|:--|:--|
| POST | `/api/v1/chat/sessions` | セッション作成 |
| GET | `/api/v1/chat/sessions` | セッション一覧 |
| GET | `/api/v1/chat/sessions/{id}` | セッション詳細 |
| POST | `/api/v1/chat/sessions/{id}/messages` | メッセージ送信 (SSEストリーミング対応) |
| DELETE | `/api/v1/chat/sessions/{id}` | セッション削除 |

### ドキュメント

| メソッド | エンドポイント | 説明 |
|:--|:--|:--|
| POST | `/api/v1/documents/upload` | ドキュメントアップロード |
| GET | `/api/v1/documents` | ドキュメント一覧 |
| DELETE | `/api/v1/documents/{id}` | ドキュメント削除 |

### 評価

| メソッド | エンドポイント | 説明 |
|:--|:--|:--|
| POST | `/api/v1/evaluation/run` | RAG評価実行 |

### ヘルスチェック

| メソッド | エンドポイント | 説明 |
|:--|:--|:--|
| GET | `/health` | ヘルスチェック |

## はじめ方

### 前提条件

- Python 3.11以上
- Docker / Docker Compose (オプション)
- [Ollama](https://ollama.ai/) (ローカルLLM使用時)

### ローカル実行

```bash
# リポジトリをクローン
git clone https://github.com/miruky/llm-rag-chatbot.git
cd llm-rag-chatbot

# 仮想環境の作成と依存関係のインストール
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Ollamaモデルの取得 (ローカルLLM使用時)
ollama pull llama3.2

# APIサーバーの起動
python -m src.main

# 別ターミナルでStreamlit UIの起動
streamlit run ui/app.py
```

### Docker Compose

```bash
docker compose up -d
```

3つのサービスが起動します:
- **API**: http://localhost:8000 (FastAPI + Swagger UI)
- **UI**: http://localhost:8501 (Streamlit)
- **Ollama**: http://localhost:11434 (LLMサーバー)

### テスト実行

```bash
# 全テスト実行
pytest

# カバレッジ付き
pytest --cov=src

# リント
ruff check src/ tests/
```

## 設計方針

**クリーンアーキテクチャ** — models → repositories → services → API の依存方向を統一し、各層を疎結合に保っています。DIコンテナによるサービス解決で、テスタビリティを確保しています。

**プラガブルなLLMバックエンド** — `BaseLLMClient` を抽象基底クラスとし、Ollama / HuggingFace / OpenAI互換の3つのクライアントを差し替え可能にしています。環境変数1つで切り替えられます。

**ベクトルストアの抽象化** — `BaseVectorStore` インターフェースにより、ChromaDB と FAISS を透過的に切り替え可能です。

**RAGパイプラインの段階的処理** — クエリ → 埋め込み → ベクトル検索 → リランキング → コンテキスト構築 → LLM応答の各ステップを独立したコンポーネントとして実装し、個別テスト・差し替えが容易です。

**ML評価フレームワーク内蔵** — Precision@K, MRR, nDCG などの検索指標と ROUGE-L などの生成指標を組み込み、RAGパイプラインの品質を定量評価できます。

## ライセンス

[MIT License](LICENSE)

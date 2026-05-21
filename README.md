# Exchange AI Agent

This repository contains **five implementations** of AbanPrime (آبان پرایم) currency-exchange AI assistants, showcasing progressive complexity—from structured outputs only, to live API tools, RAG FAQ retrieval, and multi-agent transaction handoffs.

---

## 🚀 Project Overview

### Solution 1: Structured Output Baseline (`v2_structured_output.py`)

A minimal chatbot that returns typed exchange deal fields without external tools or APIs.

- **Framework:** OpenAI Agents SDK (`Agent`, `Runner`)
- **Output:** Pydantic `Exchange` model (currencies, amount, rate, fee, accounts)
- **Features:** Persian/English deal parsing from natural language
- **Setup:** `OPENAI_API_KEY` via `.env`
- **Run:** `python v2_structured_output.py`

---

### Solution 2: Live Rates via Tool Calls (`v3_tool_calls.py`)

Adds real-time AbanPrime market data through a single function tool.

- **Framework:** OpenAI Agents SDK with `@function_tool`
- **Tool:** `get_exchange_rate` → AbanPrime futures API (USDT–AED, USDT–IRT, AED–IRT)
- **Output:** Structured `ExchangeRate` (buy/sell prices, action, explanation)
- **Features:** Persian keyword detection helpers; API connectivity test (`test_apis`)
- **Setup:** `OPENAI_API_KEY`, optional `MODEL_CHOICE`
- **Run:** `python v3_tool_calls.py`

---

### Solution 3: RAG FAQ Assistant (`rag_agent_v2.py`)

Combines vector search over AbanPrime FAQ with a demo rate tool.

- **Framework:** OpenAI Agents SDK + Pinecone + Sentence Transformers
- **Memory / RAG:** Pinecone index (`faq-namespace`) with `heydariAI/persian-embeddings`
- **Tools:** `query_knowledge_base` (RAG), `get_exchange_rates` (mock rates for demo pairs)
- **Output:** `ExchangeInfo` (service name, availability, details, next steps)
- **Features:** FAQ-first answers; safety rules (no sensitive account data)
- **Setup:** `OPENAI_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`
- **Run:** `python rag_agent_v2.py`

---

### Solution 4: Production-Style Exchange Agent (`Order_Exchange_Agent.py`)

Full AbanPrime assistant: live rates, Persian RAG, and friendly structured responses.

- **Framework:** OpenAI Agents SDK
- **RAG:** Pinecone FAQ retrieval (`query_knowledge_base`)
- **Rates:** Live AbanPrime API only (no fallback fake rates)
- **Output:** `ExchangeInfo` with optional suggested next steps
- **Persona:** Warm, informal Persian (*تو*, greetings, conversational tone)
- **Integration:** `process_query()`, `generate_response_text()` for app use
- **Handoff:** Intended transfer to `order_agent` (not defined in repo—see note below)
- **Setup:** `OPENAI_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `MODEL_CHOICE`
- **Run:** `python Order_Exchange_Agent.py`

---

### Solution 5: Multi-Agent Handoffs & Transactions (`Agent_handoffs_transaction.py`)

Complete two-agent system: exchange support hands off to transaction handling.

- **Framework:** OpenAI Agents SDK with agent `handoffs`
- **Agents:**
  - `exchange_agent` — rates, FAQ, general support
  - `transaction_agent` — orders, drafts, confirmation
- **Tools:** `get_exchange_rate`, `create_transaction_draft`, `confirm_transaction`, `query_knowledge_base`
- **Transaction flow:** Draft → Persian summary → user confirms → completed transaction
- **Storage:** In-memory `transaction_drafts` (prototype; not a persistent DB)
- **Output:** `ExchangeInfo` / `TransactionDraft`
- **Setup:** Same as Solution 4
- **Run:** `python Agent_handoffs_transaction.py`

---

## 🎯 RAG & Knowledge Base (Solutions 3–5)

| Capability | Behavior |
|------------|----------|
| **Storage** | FAQ chunks indexed in Pinecone (`faq-namespace`) |
| **Embeddings** | `heydariAI/persian-embeddings` |
| **Retrieval** | Top-5 similarity search per user query |
| **Usage** | Agent calls `query_knowledge_base` before answering service questions |
| **Context** | Retrieved FAQ text grounds AbanPrime-specific replies |

---

## 💱 Live Exchange Rates (Solutions 2, 4, 5)

| Pair | API endpoint |
|------|----------------|
| USDT ↔ AED | `https://api.abanprime.com/futures/market/USDT-AED` |
| USDT ↔ IRT | `https://api.abanprime.com/futures/market/USDT-IRT` |
| AED ↔ IRT | `https://api.abanprime.com/futures/market/AED-IRT` |

- **Currencies:** USDT, AED, IRT (IRR normalized to IRT)
- **Pricing:** Buy intent uses sell price; sell intent uses buy price
- **Language:** Persian (Farsi) primary; English supported in instructions

---

## 🏗️ Architecture

```
User query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  OpenAI Agents SDK (Agent + Runner + function_tool)      │
└─────────────────────────────────────────────────────────┘
    │                    │                    │
    ▼                    ▼                    ▼
 Pinecone RAG      AbanPrime Futures API   Multi-agent handoff
 (FAQ namespace)   (live order book)       (exchange → transaction)
```

| Layer | Technology |
|-------|------------|
| **AI** | OpenAI GPT (`gpt-4o` default via `MODEL_CHOICE`) |
| **Agents** | OpenAI Agents SDK |
| **Vector DB** | Pinecone (FAQ / RAG) |
| **Embeddings** | Sentence Transformers (Persian) |
| **Market data** | AbanPrime REST API |
| **Schemas** | Pydantic structured outputs |

**Evolution path:** v2 (schema only) → v3 (API tools) → rag v2 (RAG + mock rates) → Order agent (RAG + live rates) → Handoffs (RAG + rates + transactions).

---

## 📋 Requirements

- **Python** 3.10+
- **OpenAI API key**
- **Pinecone API key** (Solutions 3, 4, 5)
- **Internet access** (API + model download on first run)

### Dependencies

```bash
pip install openai python-dotenv pydantic requests \
            sentence-transformers pinecone-client
# OpenAI Agents SDK — install the package that provides:
#   from agents import Agent, Runner, function_tool
```

| Package | Used in |
|---------|---------|
| `openai` | All solutions |
| `python-dotenv` | All |
| `pydantic` | All |
| `requests` | v3, Order, Handoffs |
| `sentence-transformers` | rag v2, Order, Handoffs |
| `pinecone-client` | rag v2, Order, Handoffs |
| `agents` / `openai-agents` | All |

---

## 🚀 Quick Start

1. **Choose your version** (start simple → add complexity):

   | Goal | File |
   |------|------|
   | Learn structured outputs | `v2_structured_output.py` |
   | Live rates only | `v3_tool_calls.py` |
   | FAQ / RAG only | `rag_agent_v2.py` |
   | Rates + FAQ (friendly UI text) | `Order_Exchange_Agent.py` |
   | Full deal flow with handoffs | `Agent_handoffs_transaction.py` |

2. **Create virtual environment and install dependencies:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install openai python-dotenv pydantic requests sentence-transformers pinecone-client
   ```

3. **Set environment variables** (create `.env` in project root):

   ```env
   OPENAI_API_KEY=your-key
   PINECONE_API_KEY=your-key          # Solutions 3–5
   PINECONE_INDEX_NAME=aban-rag-persian-faq-v1-3-21thapril
   MODEL_CHOICE=gpt-4o
   ```

4. **Run the chosen script:**

   ```bash
   python v2_structured_output.py
   python v3_tool_calls.py
   python rag_agent_v2.py
   python Order_Exchange_Agent.py
   python Agent_handoffs_transaction.py
   ```

---

## 📁 Repository Layout

| File | Role |
|------|------|
| `v2_structured_output.py` | Baseline structured exchange schema |
| `v3_tool_calls.py` | Live rate tool + `ExchangeRate` output |
| `rag_agent_v2.py` | Pinecone RAG + mock rates |
| `Order_Exchange_Agent.py` | RAG + live rates + `ExchangeInfo` |
| `Agent_handoffs_transaction.py` | Two-agent handoffs + transaction drafts |

---

## ⚠️ Notes

- **`Order_Exchange_Agent.py`:** References `order_agent` and `handoff` imports that are not fully wired in this repo; use `Agent_handoffs_transaction.py` for a working handoff implementation.
- **`rag_agent_v2.py`:** `get_exchange_rates` uses mock data; Solutions 4–5 use real AbanPrime APIs.
- **Transactions:** Drafts in Solution 5 are stored in memory only—restart clears them.

---

## 🔒 Security

- Do not commit `.env` or API keys.
- Agents are instructed not to return account numbers, cards, or phone numbers.
- Use live API rates only in production paths (Solutions 2, 4, 5).

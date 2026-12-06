![Memory for AI Agents](banner.png)

# agent-memory

**Persistent memory for AI agents: facts that stay, episodes that fade, recall by meaning — in one JSON file and pure Python.**

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)

An agent without memory starts every conversation as a stranger. Bolting
on memory is easy to do badly: one flat list where a stale fact and a
fresh one fight, and nothing is ever forgotten. This project implements
the two kinds of memory agents actually need, kept separate:

- **Semantic** — facts that stay true (preferences, names, decisions).
  Stored under a key; remembering the same key *replaces* the old fact.
- **Episodic** — things that happened. Recall score decays with a
  30-day half-life; recalling an episode refreshes it.

Recall is by meaning (local embeddings + cosine similarity), everything
persists in one JSON file, and `forget` exists because a memory system
without deletion is a liability, not a feature.

## What it does

- `remember` / `recall` / `forget` over a persistent JSON store
- Semantic facts keyed by subject, replaced on update — never duplicated
- Episodic memories decay over time and refresh when recalled
- Fully local embeddings (hashing + light stemming), no API key, deterministic

## Demo

```console
$ python main.py demo

Q: how should I send the invoice?
  [semantic] (0.12) User prefers invoices by email, never by phone
  ...

Q: what happened with deliveries?
  [episodic] (0.24) The delivery van broke down last winter and deliveries were late for a week
```

## Architecture

```mermaid
flowchart LR
    A[Agent] -->|remember| B[MemoryStore]
    A -->|recall query| B
    B --> C[Embedder<br/>local hashing + stemming]
    B --> D{Kind}
    D -->|semantic| E[Full-strength score<br/>keyed replacement]
    D -->|episodic| F[Score x decay<br/>refresh on recall]
    E --> G[Top-k memories]
    F --> G
    B --- H[(memory.json)]
```

## Quick start

```bash
git clone https://github.com/Butterfly-ai-studios/agent-memory.git
cd agent-memory
python main.py demo
python main.py remember "The user prefers email over phone" --kind semantic --key contact_pref
python main.py recall "how should I contact the user?"
python -m unittest discover -s tests
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MEMORY_FILE` | `memory.json` | Store location (or pass `--file`) |

## How this maps to a production system

Long-term memory is what turns a stateless chatbot into a returning
assistant — the companion behaviour in YouPari and the tenant context in
my SaaS work both need it. Production adds:

- **Real embedding models** in place of the local hashing embedder (one class swap, by design)
- **A vector database** (pgvector) with per-user / per-tenant isolation on every recall
- **Write discipline** — an LLM decides what is worth remembering, with the same replace-on-key rule for facts
- **Privacy controls** — recall audit logs and user-visible "what do you remember about me" with delete, which the `forget` path here anticipates

## Project structure

```
memory/
  embed.py   local hashing embedder with stemming + cosine
  store.py   MemoryStore: remember / recall / forget, decay, persistence
main.py      CLI: remember / recall / demo
tests/       recall, replacement, decay, forget and persistence tests
```

## License

MIT — see [LICENSE](LICENSE).

---
Built by [Masud Hossen](https://github.com/Butterfly-ai-studios) — AI product builder (VOOQIO, Foundqio). Part of a 10-project AI engineering portfolio.

"""The memory store.

Two kinds of memory, because agents need both:

* **episodic** - things that happened: conversations, events, outcomes.
  Stored with a timestamp and a decay: an episode's recall score fades
  with age unless it is recalled, which refreshes it.
* **semantic** - facts that stay true: preferences, names, decisions.
  No decay; a fact is recalled at full strength until it is replaced.

``remember`` with the same semantic key replaces the old fact - that is
how "my favourite colour is blue" later becomes "...is green" without
the agent holding both. Everything persists in one JSON file.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field

from .embed import cosine, embed

EPISODIC_HALF_LIFE_DAYS = 30.0


@dataclass
class Memory:
    id: str
    kind: str                 # "episodic" | "semantic"
    text: str
    key: str | None           # semantic memories: the fact's subject key
    created_at: float
    last_recalled_at: float
    recall_count: int = 0
    vector: list[float] = field(default_factory=list)


class MemoryStore:
    def __init__(self, path: str = "memory.json"):
        self.path = path
        self.memories: list[Memory] = []
        if os.path.exists(path):
            self.memories = [Memory(**row) for row in json.loads(open(path).read())]

    # -- writing ---------------------------------------------------------
    def remember(self, text: str, kind: str = "episodic", key: str | None = None) -> Memory:
        now = time.time()
        if kind == "semantic" and key:
            self.memories = [m for m in self.memories
                             if not (m.kind == "semantic" and m.key == key)]
        memory = Memory(id=uuid.uuid4().hex[:8], kind=kind, text=text, key=key,
                        created_at=now, last_recalled_at=now, vector=embed(text))
        self.memories.append(memory)
        self._save()
        return memory

    # -- reading ---------------------------------------------------------
    def recall(self, query: str, k: int = 3, now: float | None = None) -> list[tuple[Memory, float]]:
        now = now if now is not None else time.time()
        query_vec = embed(query)
        scored = []
        for memory in self.memories:
            score = cosine(query_vec, memory.vector)
            if memory.kind == "episodic":
                age_days = (now - memory.last_recalled_at) / 86400.0
                score *= 0.5 ** (age_days / EPISODIC_HALF_LIFE_DAYS)
            scored.append((memory, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        top = [(m, s) for m, s in scored[:k] if s > 0]
        for memory, _ in top:  # recalling refreshes an episode
            memory.last_recalled_at = now
            memory.recall_count += 1
        if top:
            self._save()
        return top

    def forget(self, memory_id: str) -> bool:
        before = len(self.memories)
        self.memories = [m for m in self.memories if m.id != memory_id]
        self._save()
        return len(self.memories) < before

    def _save(self) -> None:
        with open(self.path, "w") as fh:
            json.dump([asdict(m) for m in self.memories], fh)

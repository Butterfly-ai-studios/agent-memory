import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory.store import MemoryStore


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "memory.json")
        self.store = MemoryStore(self.path)

    def test_semantic_recall(self):
        self.store.remember("User prefers invoices by email", kind="semantic", key="contact")
        hits = self.store.recall("how should I send the invoice, email or phone?")
        self.assertTrue(hits)
        self.assertIn("email", hits[0][0].text)

    def test_semantic_key_replaces_fact(self):
        self.store.remember("Favourite colour is blue", kind="semantic", key="colour")
        self.store.remember("Favourite colour is green", kind="semantic", key="colour")
        facts = [m for m in self.store.memories if m.key == "colour"]
        self.assertEqual(len(facts), 1)
        self.assertIn("green", facts[0].text)

    def test_episodic_decay(self):
        old = self.store.remember("The van broke down")
        fresh = self.store.remember("The van was repaired")
        month_later = time.time() + 31 * 86400
        hits = dict((m.id, s) for m, s in self.store.recall("van", now=month_later))
        self.assertGreater(hits[fresh.id], hits[old.id])  # both decay, older was recalled longer ago

    def test_forget(self):
        m = self.store.remember("Temporary note")
        self.assertTrue(self.store.forget(m.id))
        self.assertEqual(self.store.memories, [])

    def test_persistence(self):
        self.store.remember("Persisted fact", kind="semantic", key="p")
        reloaded = MemoryStore(self.path)
        self.assertEqual(len(reloaded.memories), 1)


if __name__ == "__main__":
    unittest.main()

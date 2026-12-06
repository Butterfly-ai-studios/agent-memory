"""CLI:
    python main.py remember "The user prefers email over phone" --kind semantic --key contact_pref
    python main.py recall "how should I contact the user?"
    python main.py demo
"""
import argparse

from memory.store import MemoryStore


def demo(store: MemoryStore) -> None:
    store.remember("User's name is Rahim and he runs a small bakery", kind="semantic", key="user_profile")
    store.remember("User prefers invoices by email, never by phone", kind="semantic", key="contact_pref")
    store.remember("On Tuesday the user asked for a quote for 200 wedding cakes")
    store.remember("The delivery van broke down last winter and deliveries were late for a week")
    for query in ("how should I send the invoice?", "what happened with deliveries?"):
        print(f"\nQ: {query}")
        for memory, score in store.recall(query):
            print(f"  [{memory.kind}] ({score:.2f}) {memory.text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["remember", "recall", "demo"])
    parser.add_argument("text", nargs="?", default="")
    parser.add_argument("--kind", default="episodic", choices=["episodic", "semantic"])
    parser.add_argument("--key", default=None)
    parser.add_argument("--file", default="memory.json")
    args = parser.parse_args()
    store = MemoryStore(args.file)
    if args.command == "remember":
        m = store.remember(args.text, kind=args.kind, key=args.key)
        print(f"remembered [{m.kind}] {m.id}: {m.text}")
    elif args.command == "recall":
        for memory, score in store.recall(args.text):
            print(f"[{memory.kind}] ({score:.2f}) {memory.text}")
    else:
        demo(store)

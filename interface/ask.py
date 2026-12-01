"""Ask questions about your documents in the Terminal.
Run: python ask.py   (type 'exit' to quit)
"""
import rag

MAX_HISTORY = 6        # last 3 question/answer pairs


def main():
    history = []
    print("Ask your documents (type 'exit' to quit)")

    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue

        try:
            reply, chunks = rag.answer(q, history)
        except Exception as e:
            print(f"\n[Error] {e}\nIs Ollama open and Milvus running (docker ps)?")
            continue

        print(f"\nAI: {reply}\n")
        print("Sources:")
        for c in chunks:
            print(f"  {c['score']:.3f}  {c['source']} ({c['location']}) ({c['text']})")

        history = (history + [{"role": "user", "content": q},
                              {"role": "assistant", "content": reply}])[-MAX_HISTORY:]


if __name__ == "__main__":
    main()
"""Ask questions about your documents in the Terminal.
v5: answers come from the agent (tools: search_docs + Excel tools).
Run: python ask.py          agent (shows each tool call)
     python ask.py --rag    old plain RAG, to compare
Type 'exit' to quit.
"""
import argparse

import agent
import rag

MAX_HISTORY = 6        # last 3 question/answer pairs


def main():
    parser = argparse.ArgumentParser(description="Ask your documents.")
    parser.add_argument("--rag", action="store_true", help="use plain RAG instead of the agent")
    args = parser.parse_args()

    history = []
    mode = "plain RAG" if args.rag else "agent"
    print(f"Ask your documents ({mode}, type 'exit' to quit)")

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
            if args.rag:
                reply, sources = rag.answer(q, history)
            else:
                reply, sources = agent.answer(q, history, verbose=True)
        except Exception as e:
            print(f"\n[Error] {e}\nIs Ollama open and Milvus running (docker ps)?")
            continue

        print(f"\nAI: {reply}\n")
        if sources:
            print("Sources:")
            for s in sources:
                score = f"{s['score']:.3f}  " if "score" in s else ""      # only plain RAG has scores
                print(f"  {score}{s['source']} ({s['location']})")

        history = (history + [{"role": "user", "content": q},
                              {"role": "assistant", "content": reply}])[-MAX_HISTORY:]


if __name__ == "__main__":
    main()
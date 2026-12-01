"""v5 step 1: see tool calling in action.
Run: python tools_test.py
"""
from datetime import date

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

import rag
from tool import search_docs

@tool
def today() -> str:
    """Get today's date (YYYY-MM-DD). Use for any question about the current date."""
    return date.today().isoformat()


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers exactly."""
    return a * b


# TOOLS = {t.name: t for t in (today, multiply)}
TOOLS = {
    "today": today,
    "multiply": multiply,
    "search_docs": search_docs
}
llm = rag.llm.bind_tools(list(TOOLS.values()))


def ask(question):
    print(f"\nQ: {question}")
    messages = [HumanMessage(question)]

    reply = llm.invoke(messages)                      # 1. Qwen: answer directly, or request a tool?
    
    if not reply.tool_calls:
        print("   (no tool used)")
        print("A:", reply.content)
        return

    messages.append(reply)
    for call in reply.tool_calls:                     # 2. our code runs each requested tool
        result = TOOLS[call["name"]].invoke(call["args"])
        print(f"   tool: {call['name']}({call['args']}) → {result}")
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    final = llm.invoke(messages)                      # 3. Qwen answers using the tool results
    print("A:", final.content)


if __name__ == "__main__":
    # ask("What is today's date?")
    # ask("What is 1234.5 times 6789?")
    ask("give me my flat over all expenses. and give me breakdown")
    # ask("What is my PAN number?")

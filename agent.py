"""v5 Step 4: agent loop — Qwen picks tools (several in a row if needed), then answers.

    question → Qwen → tool call(s) → our code runs them → results back to Qwen → … → final answer

Run:  python agent.py                      (test questions below)
      python agent.py "your question"      (one question)
"""
import sys
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import excel_tools
import rag
import tools

MAX_STEPS = 5               # most model calls with tools per question (stops endless loops)
MAX_TOOL_CHARS = 3000       # longer tool results are cut (keeps the 4096-token context safe)
CONTEXT_LIMIT = 4096        # = OLLAMA_CONTEXT_LENGTH; only used for the warning below

TOOLS = [tools.search_docs, excel_tools.excel_overview, excel_tools.excel_rows, excel_tools.excel_stats]
BY_NAME = {t.name: t for t in TOOLS}

SYSTEM = """You are a private assistant that answers questions about the user's own files.
Today is {today} ({weekday}).

How to choose a tool:
- Spreadsheet tables (listed below): for totals, averages, counts, best/worst, latest or
  previous entries, date ranges, or day/week/month analysis, use excel_stats (numbers) or
  excel_rows (entries). Use the exact column names listed below. Never add up numbers yourself.
  Call excel_overview only if you need to see a column's type or example values.
- For "last N days" use last_days=N. Never calculate dates yourself.
- Everything else (PDFs, Word files, scanned ID cards, certificates, sheets that are not
  tables): use search_docs.
- If a tool result starts with "Error:", read it, fix the arguments and call the tool again.

How to answer:
- Answer ONLY from the tool results. If they don't contain the answer, say
  "I couldn't find that in the documents."
- Keep it short, and say which file the answer came from.

Spreadsheet tables:
{tables}"""


# ---------- Building the prompt ----------
def table_listing():
    """One line per real table sheet, with its column names, so Qwen can skip excel_overview."""
    lines = []
    for name in excel_tools.excel_files():
        try:
            sheets = excel_tools.tables(name)
        except Exception as e:                       # unreadable file: skip it, don't break every question
            lines.append(f"- {name}: could not be read ({e})")
            continue
        for sheet, df in sheets.items():
            lines.append(f"- {name} | sheet '{sheet}' | columns: {', '.join(map(str, df.columns))}")
    return "\n".join(lines) or "(no spreadsheet tables)"


def system_prompt():
    today = date.today()
    return SYSTEM.format(today=today.isoformat(), weekday=today.strftime("%A"), tables=table_listing())


def history_messages(history):
    """ask.py / bot.py keep history as [{"role": "user"|"assistant", "content": ...}]."""
    kinds = {"user": HumanMessage, "assistant": AIMessage}
    return [kinds[h["role"]](h["content"]) for h in history or [] if h["role"] in kinds]


# ---------- Running one tool call ----------
def call_key(call):
    return call["name"], repr(sorted(call["args"].items()))


def run_tool(call, done):
    """Run the tool Qwen asked for. Problems come back as text, so Qwen can react."""
    key = call_key(call)
    tool = BY_NAME.get(call["name"])
    if tool is None:
        result = f"Error: unknown tool '{call['name']}'. Tools: {', '.join(BY_NAME)}"
    else:
        try:
            result = str(tool.invoke(call["args"]))
        except Exception as e:                       # e.g. wrong argument type, Milvus down
            result = f"Error: {type(e).__name__}: {e}"
    if len(result) > MAX_TOOL_CHARS:
        result = result[:MAX_TOOL_CHARS] + "\n…(cut; ask for fewer rows or a shorter date range)"
    done[key] = result
    return result


# ---------- The loop ----------
def answer(question, history=None, verbose=True):
    """Return (reply, steps). steps = [(tool name, args), …] for showing sources."""
    tools.refresh_tool_descriptions()                # new / deleted files since the last question
    llm = rag.llm.bind_tools(TOOLS)                  # bind AFTER refreshing: bind_tools copies the descriptions
    messages = [SystemMessage(system_prompt()), *history_messages(history), HumanMessage(question)]
    steps, done = [], {}

    for _ in range(MAX_STEPS):
        reply = llm.invoke(messages)
        messages.append(reply)
        used = (reply.usage_metadata or {}).get("input_tokens")
        if verbose and used:
            warn = "  ⚠️ close to the limit: Ollama drops the OLDEST text (the rules!)" if used > CONTEXT_LIMIT - 500 else ""
            print(f"   context: {used} / {CONTEXT_LIMIT} tokens{warn}")

        if not reply.tool_calls:                     # no tool requested = this is the final answer
            return reply.content, steps

        if any(call_key(c) in done for c in reply.tool_calls):
            messages.pop()                           # same call again = stuck in a loop → stop now
            if verbose:
                print("   🔁 repeated tool call, forcing an answer")
            break

        for call in reply.tool_calls:
            result = run_tool(call, done)
            steps.append((call["name"], call["args"]))
            if verbose:
                first = result.splitlines()[0] if result else ""
                print(f"   🔧 {call['name']}({call['args']})\n      → {first[:150]}")
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    # Out of steps (or looping): one last call WITHOUT tools, so it has to answer with what it has.
    messages.append(HumanMessage("Answer now using only the tool results above."))
    return rag.llm.invoke(messages).content, steps


TEST_QUESTIONS = [
    "What was my latest workout?",
    "How many km did I cover in October 2026?",
    "What was my average heart rate per month?",
    "Show my workouts from the last 10 days.",
    "What is the name on my PAN card?",
]

if __name__ == "__main__":
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else TEST_QUESTIONS
    for q in questions:
        print(f"\nQ: {q}")
        reply, steps = answer(q)
        print(f"A: {reply}")
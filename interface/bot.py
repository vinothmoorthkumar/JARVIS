"""v5 — Telegram bot that answers from your documents with the agent (search_docs + Excel tools).
Run: python bot.py   (Ctrl + C to stop)
"""
import asyncio
import logging
import os

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

import agent

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_USERS = {int(x) for x in os.getenv("ALLOWED_USER_IDS", "").split(",") if x.strip()}
MAX_HISTORY = 6                     # last 3 question/answer pairs per chat
MAX_SOURCES = 5                     # source lines shown under an answer

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)   # httpx logs URLs that contain the bot token
log = logging.getLogger("bot")

histories = {}                      # chat_id → list of {"role", "content"}
rag_lock = asyncio.Lock()           # one question at a time (8 GB RAM, OLLAMA_NUM_PARALLEL=1)


# ---------- Helpers ----------
def is_allowed(update: Update) -> bool:
    return update.effective_user.id in ALLOWED_USERS


def format_sources(sources):
    """One line per unique file + location (agent sources are already unique)."""
    lines = [f"📄 {s['source']} ({s['location']})" for s in sources[:MAX_SOURCES]]
    if len(sources) > MAX_SOURCES:
        lines.append(f"…and {len(sources) - MAX_SOURCES} more")
    return "\n".join(lines)


async def keep_typing(bot, chat_id, stop: asyncio.Event):
    """Telegram's 'typing…' lasts ~5 s, so repeat it until the answer is ready."""
    while not stop.is_set():
        await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        try:
            await asyncio.wait_for(stop.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


# ---------- Handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        await update.message.reply_text("Sorry, this bot is private.")
        return
    await update.message.reply_text(
        "Hi! Ask me anything about your documents and spreadsheets.\n/reset — clear conversation memory"
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        return
    histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Memory cleared.")


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update):
        await update.message.reply_text("Sorry, this bot is private.")
        return

    chat_id = update.effective_chat.id
    question = update.message.text.strip()
    history = histories.get(chat_id, [])

    stop = asyncio.Event()
    typing = asyncio.create_task(keep_typing(context.bot, chat_id, stop))
    try:
        async with rag_lock:
            # agent.answer is blocking (several Ollama calls + tools) → run it in a worker thread
            reply, sources = await asyncio.to_thread(agent.answer, question, history, False)
    except Exception:
        log.exception("Agent failed")
        await update.message.reply_text("⚠️ Something went wrong. Is Ollama open and Milvus running?")
        return
    finally:
        stop.set()
        await typing

    # Log which tools were used, not the answer text (answers can contain private data)
    log.info("Answered with tools: %s", sorted({s["tool"] for s in sources}) or "none")

    histories[chat_id] = (history + [{"role": "user", "content": question},
                                     {"role": "assistant", "content": reply}])[-MAX_HISTORY:]

    text = reply
    if sources:
        text += "\n\nSources:\n" + format_sources(sources)

    for i in range(0, len(text), 4000):          # Telegram limit is 4096 chars per message
        await update.message.reply_text(text[i:i + 4000])


# ---------- Main ----------
def main():
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN missing in .env")
    if not ALLOWED_USERS:
        raise SystemExit("ALLOWED_USER_IDS missing in .env")

    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, ask))

    log.info("Bot is running with the agent (Ctrl + C to stop)")
    app.run_polling()


if __name__ == "__main__":
    main()
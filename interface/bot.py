import asyncio
import logging
import os

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

import rag

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_USERS = {int(x) for x in os.getenv("ALLOWED_USER_IDS", "").split(",") if x.strip()}
MAX_HISTORY = 6                     # last 3 question/answer pairs per chat

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)   # httpx logs URLs that contain the bot token
log = logging.getLogger("bot")

histories = {}                      # chat_id → list of {"role", "content"}
rag_lock = asyncio.Lock()           # one question at a time (8 GB RAM, OLLAMA_NUM_PARALLEL=1)


# ---------- Helpers ----------
def is_allowed(update: Update) -> bool:
    return update.effective_user.id in ALLOWED_USERS


def format_sources(chunks):
    """One line per unique file + location."""
    seen, lines = set(), []
    for c in chunks:
        key = (c["source"], c["location"])
        if key not in seen:
            seen.add(key)
            lines.append(f"📄 {c['source']} ({c['location']}) · {c['score']:.2f}")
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
        "Hi! Ask me anything about your documents.\n/reset — clear conversation memory"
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
            # rag.answer is blocking (calls Ollama + Milvus) → run it in a worker thread
            reply, chunks = await asyncio.to_thread(rag.answer, question, history)
    except Exception:
        log.exception("RAG failed")
        await update.message.reply_text("⚠️ Something went wrong. Is Ollama open and Milvus running?")
        return
    finally:
        stop.set()
        await typing

    histories[chat_id] = (history + [{"role": "user", "content": question},
                                     {"role": "assistant", "content": reply}])[-MAX_HISTORY:]

    text = reply
    # if chunks:
    #     text += "\n\nSources:\n" + format_sources(chunks)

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

    log.info("Bot is running with RAG (Ctrl + C to stop)")
    app.run_polling()


if __name__ == "__main__":
    main()
import asyncio
import logging
import mimetypes
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from telegram import Update
from telegram.ext import (
    ApplicationBuilder, CommandHandler, ContextTypes,
    MessageHandler, filters
)

# .env faylini bot.py turgan papkadan yuklaydi.
load_dotenv(Path(__file__).with_name(".env"))

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("nexora-bot")

if not BOT_TOKEN:
    raise RuntimeError(".env faylida BOT_TOKEN yo'q.")
if not GEMINI_API_KEY:
    raise RuntimeError(".env faylida GEMINI_API_KEY yo'q.")

ai_client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_INSTRUCTION = (
    "Sen NEXORA AI nomli universal yordamchisan. Foydalanuvchi qaysi tilda yozsa, "
    "o'sha tilda javob ber. Aniq, foydali va tushunarli javob ber. "
    "Dasturlashda koddagi xatolarni topib, ishlaydigan yechim ko'rsat."
)

USER_SESSIONS: dict[int, list[types.Content]] = {}

def get_history(chat_id: int) -> list[types.Content]:
    return USER_SESSIONS.setdefault(chat_id, [])

def trim_history(chat_id: int, max_messages: int = 24) -> None:
    history = get_history(chat_id)
    if len(history) > max_messages:
        del history[:-max_messages]

async def send_long_reply(update: Update, text: str) -> None:
    if not update.message:
        return
    clean = (text or "Javob shakllantirilmadi.").strip()
    for i in range(0, len(clean), 4000):
        await update.message.reply_text(clean[i:i + 4000])

async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message:
        await update.message.reply_text(
            "Salom! Men NEXORA AI botiman.\n\n"
            "Menga matn, rasm, ovozli xabar yoki fayl yuborishingiz mumkin.\n"
            "/clear — suhbat xotirasini tozalash."
        )

async def clear_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message and update.effective_chat:
        USER_SESSIONS[update.effective_chat.id] = []
        await update.message.reply_text("Suhbat xotirasi tozalandi.")

async def ask_gemini(chat_id: int, user_parts: list[types.Part], history_label: str) -> str:
    history = get_history(chat_id)
    contents = history + [types.Content(role="user", parts=user_parts)]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.7,
    )
    response = await asyncio.to_thread(
        ai_client.models.generate_content,
        model=MODEL_NAME,
        contents=contents,
        config=config,
    )
    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("Gemini bo'sh javob qaytardi.")

    history.append(types.Content(
        role="user",
        parts=[types.Part.from_text(text=history_label)]
    ))
    history.append(types.Content(
        role="model",
        parts=[types.Part.from_text(text=answer)]
    ))
    trim_history(chat_id)
    return answer

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.effective_chat or not update.message.text:
        return
    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")
    try:
        answer = await ask_gemini(
            chat_id, [types.Part.from_text(text=user_text)], user_text
        )
        await send_long_reply(update, answer)
    except Exception:
        logger.exception("Telegram text request failed")
        await update.message.reply_text(
            "NEXORA AI hozir javob bera olmadi. Server terminalidagi xatoni tekshiring."
        )

async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg or not update.effective_chat:
        return

    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")
    tg_file = None
    mime_type = None
    suffix = ""
    label = "Foydalanuvchi fayl yubordi."

    if msg.photo:
        tg_file = await msg.photo[-1].get_file()
        mime_type, suffix, label = "image/jpeg", ".jpg", "[Rasm yuborildi]"
    elif msg.voice:
        tg_file = await msg.voice.get_file()
        mime_type = msg.voice.mime_type or "audio/ogg"
        suffix, label = ".ogg", "[Ovozli xabar yuborildi]"
    elif msg.audio:
        tg_file = await msg.audio.get_file()
        mime_type = msg.audio.mime_type or "audio/mpeg"
        suffix, label = ".mp3", "[Audio yuborildi]"
    elif msg.video:
        tg_file = await msg.video.get_file()
        mime_type = msg.video.mime_type or "video/mp4"
        suffix, label = ".mp4", "[Video yuborildi]"
    elif msg.document:
        tg_file = await msg.document.get_file()
        file_name = msg.document.file_name or "document"
        mime_type = msg.document.mime_type or mimetypes.guess_type(file_name)[0] or "application/octet-stream"
        suffix = os.path.splitext(file_name)[1]
        label = f"[Fayl yuborildi: {file_name}]"

    if not tg_file or not mime_type:
        await msg.reply_text("Bu fayl turini o'qib bo'lmadi.")
        return

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
        await tg_file.download_to_drive(custom_path=tmp_path)
        with open(tmp_path, "rb") as file:
            file_bytes = file.read()

        if len(file_bytes) > 15 * 1024 * 1024:
            await msg.reply_text("Fayl 15 MB dan katta. Kichikroq fayl yuboring.")
            return

        prompt = (msg.caption or "Ushbu faylni tahlil qilib, aniq javob ber.").strip()
        parts = [
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            types.Part.from_text(text=prompt),
        ]
        answer = await ask_gemini(chat_id, parts, f"{label} {prompt}")
        await send_long_reply(update, answer)
    except Exception:
        logger.exception("Telegram media request failed")
        await msg.reply_text(
            "Faylni tahlil qilishda xato yuz berdi. Fayl turi, hajmi va terminaldagi xatoni tekshiring."
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                logger.warning("Temporary file could not be removed: %s", tmp_path)
def build_application():
    application = ApplicationBuilder().token(BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(CommandHandler("clear", clear_cmd))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    application.add_handler(
        MessageHandler(
            filters.PHOTO | filters.VOICE | filters.AUDIO | filters.VIDEO | filters.Document.ALL,
            handle_media,
        )
    )
    return application


def main() -> None:
    application = build_application()
    logger.info("NEXORA AI Telegram bot ishga tushmoqda...")
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
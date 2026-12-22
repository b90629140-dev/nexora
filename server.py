import asyncio
import base64
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from telegram import Update

from bot import build_application

# .env faylini shu server.py turgan papkadan yuklaydi
load_dotenv(Path(__file__).with_name(".env"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nexora")

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
MAX_FILE_BYTES = 15 * 1024 * 1024

WEBHOOK_PATH = "/telegram/webhook"
PUBLIC_URL = os.getenv("RENDER_EXTERNAL_URL", "https://nexora-q5i1.onrender.com").rstrip("/")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()

bot_app = build_application()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await bot_app.initialize()
    await bot_app.start()

    webhook_url = f"{PUBLIC_URL}{WEBHOOK_PATH}"
    kwargs: dict[str, Any] = {
        "url": webhook_url,
        "drop_pending_updates": True,
    }
    if WEBHOOK_SECRET:
        kwargs["secret_token"] = WEBHOOK_SECRET

    await bot_app.bot.set_webhook(**kwargs)
    logger.info("Telegram webhook o'rnatildi: %s", webhook_url)

    try:
        yield
    finally:
        await bot_app.stop()
        await bot_app.shutdown()


app = FastAPI(title="NEXORA AI API", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_INSTRUCTION = (
    "Sen NEXORA AI nomli universal yordamchisan. Foydalanuvchi qaysi tilda yozsa, "
    "o'sha tilda javob ber. Javoblaring aniq, foydali va tushunarli bo'lsin. "
    "Dasturlash savollarida xatolarni topib, ishlaydigan yechim ber. "
    "Learning rejimida sodda qilib bosqichma-bosqich tushuntir."
)


class ChatRequest(BaseModel):
    message: str = ""
    mode: str = "General assistant"
    session_id: str | None = None
    webSearch: bool = False
    history: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[dict[str, Any]] = Field(default_factory=list)


def make_history(history: list[dict[str, Any]]) -> list[types.Content]:
    result: list[types.Content] = []
    for item in history[-24:]:
        role = item.get("role", "user")
        role = "model" if role in ("assistant", "ai", "model") else "user"
        content = str(item.get("content", "")).strip()
        if content:
            result.append(
                types.Content(role=role, parts=[types.Part.from_text(text=content)])
            )
    return result


def attachment_parts(files: list[dict[str, Any]]) -> list[types.Part]:
    parts: list[types.Part] = []
    for file in files[:5]:
        name = str(file.get("name") or "fayl")
        mime = str(file.get("type") or "application/octet-stream")
        content = file.get("content")

        if not isinstance(content, str) or not content:
            raise HTTPException(
                status_code=400, detail=f"{name} faylining mazmuni yuborilmadi."
            )

        if content.startswith("data:") and "," in content:
            header, encoded = content.split(",", 1)
            if ";base64" not in header:
                raise HTTPException(
                    status_code=400, detail=f"{name} fayl formati noto'g'ri."
                )
            try:
                raw = base64.b64decode(encoded, validate=True)
            except Exception:
                raise HTTPException(
                    status_code=400, detail=f"{name} faylni o'qib bo'lmadi."
                )
            if len(raw) > MAX_FILE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"{name} juda katta. 15 MB dan kichik fayl yuboring.",
                )
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
        else:
            parts.append(
                types.Part.from_text(text=f"Fayl: {name}\n{content[:1_000_000]}")
            )
    return parts


@app.get("/")
def root():
    return {"name": "NEXORA AI API", "status": "online", "model": MODEL_NAME}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gemini_configured": bool(API_KEY),
        "model": MODEL_NAME,
        "message": (
            "API kalit yuklangan."
            if API_KEY
            else ".env ichida GEMINI_API_KEY topilmadi."
        ),
    }


@app.post(WEBHOOK_PATH)
async def telegram_webhook(request: Request):
    if WEBHOOK_SECRET:
        secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if secret != WEBHOOK_SECRET:
            return Response(status_code=403)

    data = await request.json()
    update = Update.de_json(data, bot_app.bot)
    await bot_app.process_update(update)
    return Response(status_code=200)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if client is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Gemini API kaliti topilmadi. server.py bilan bir papkaga .env "
                "yarating va GEMINI_API_KEY kiriting."
            ),
        )

    message = req.message.strip()
    if not message and not req.attachments:
        raise HTTPException(status_code=400, detail="Xabar yoki fayl yuboring.")

    prompt = (
        f"[Ishlash rejimi: {req.mode}]\n"
        f"{message or 'Yuborilgan faylni tahlil qil.'}"
    )
    parts = [types.Part.from_text(text=prompt)]
    parts.extend(attachment_parts(req.attachments))
    contents = make_history(req.history)
    contents.append(types.Content(role="user", parts=parts))

    config_args: dict[str, Any] = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "temperature": 0.7,
    }
    if req.webSearch:
        config_args["tools"] = [types.Tool(google_search=types.GoogleSearch())]

    try:
        response = await asyncio.to_thread(
            client.models.generate_content,
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(**config_args),
        )
        answer = (response.text or "").strip()
        if not answer:
            raise RuntimeError("Gemini bo'sh javob qaytardi.")
        return {"reply": answer, "model": MODEL_NAME}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Gemini request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Gemini xatosi ({type(exc).__name__}): {exc}",
        )
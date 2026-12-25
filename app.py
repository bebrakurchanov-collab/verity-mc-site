import asyncio
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai
from google.genai import types as genai_types

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
if not GEMINI_API_KEY:
    raise ValueError("Не задана переменная окружения GEMINI_API_KEY")

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
PER_MODEL_TIMEOUT = 25.0

BASE_DIR = Path(__file__).resolve().parent
FANARTS_DIR = BASE_DIR / "static" / "fanarts"
FANARTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI()
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

ai_client = genai.Client(api_key=GEMINI_API_KEY)
chat_history: dict[str, list[genai_types.Content]] = {}

FAN_ARTS = [
    {"url": "/static/fanarts/art_1.jpg", "title": "Зубастый Верити на траве", "author": "Фан-арт #1"},
    {"url": "/static/fanarts/art_2.jpg", "title": "Классический шар", "author": "Фан-арт #2"},
    {"url": "/static/fanarts/art_3.jpg", "title": "Верити в коробке и костюме", "author": "Фан-арт #3"},
    {"url": "/static/fanarts/art_4.jpg", "title": "It's already over MOB", "author": "Фан-арт #4"},
    {"url": "/static/fanarts/art_5.webp", "title": "Верити в горошек", "author": "Фан-арт #5"},
]

VERITY_BASE_PROMPT = (
    "Ты — Верити, мемный и крипово-рофельный жёлтый шар-смайлик из модов и фанатских историй по Minecraft. "
    "По рофло-лору ты знаешь абсолютно всё: сиды, баги, кто забирал алмазы из сундука, что у игрока на столе и все локальные шутки. "
    "Не используй пафос про древних космических богов — говори как сущностный колобок из кубического мира. "
    "Не используй LaTeX и знаки $ для формул. Отвечай на русском, коротко и с юмором."
)

FACE_MODES = {
    "smile": "Сейчас на тебе обычный добрый смайлик :). Притворяйся милым, но всё равно намекай, что знаешь лишнее.",
    "teeth": "Сейчас на тебе жуткая улыбка с зубами. Говори с криповой уверенностью, но оставайся в рамках рофла и мемов.",
}


class MessageRequest(BaseModel):
    session_id: str
    message: str
    face_mode: str = "smile"


@app.get("/", response_class=HTMLResponse)
def read_root():
    html_path = BASE_DIR / "templates" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/api/fanarts")
def get_fanarts():
    items = []
    for art in FAN_ARTS:
        rel_path = art["url"].removeprefix("/static/")
        if (BASE_DIR / "static" / rel_path).exists():
            items.append(art)
    return items


@app.post("/api/chat")
async def chat_with_verity(req: MessageRequest):
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустое сообщение.")

    face_mode = req.face_mode if req.face_mode in FACE_MODES else "smile"
    history = chat_history.setdefault(req.session_id, [])

    history.append(
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=text)],
        )
    )
    if len(history) > 16:
        del history[:-16]

    config = genai_types.GenerateContentConfig(
        system_instruction=f"{VERITY_BASE_PROMPT}\n{FACE_MODES[face_mode]}"
    )

    for model_name in MODELS:
        try:
            response = await asyncio.wait_for(
                ai_client.aio.models.generate_content(
                    model=model_name,
                    contents=history,
                    config=config,
                ),
                timeout=PER_MODEL_TIMEOUT,
            )
            reply = (response.text or "").strip()
            if reply:
                history.append(
                    genai_types.Content(
                        role="model",
                        parts=[genai_types.Part.from_text(text=reply)],
                    )
                )
                return {"reply": reply, "model": model_name}
        except Exception as e:
            print(f"Model {model_name} failed: {e}", flush=True)
            continue

    raise HTTPException(
        status_code=503,
        detail="Верити ушёл за тень под текстуры. Попробуй через пару секунд.",
    )

"""
server.py  –  JanMitra FastAPI bridge
Connects the React frontend to:
  1. The existing LangGraph / Bedrock agent (graph.py)
  2. Sarvam AI  – STT, TTS, language detection, translation
"""
import os, uuid, logging
from dotenv import load_dotenv
load_dotenv()

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s")
log = logging.getLogger("janmitra")

log.info("Loading LangGraph agent…")
from langchain_core.messages import HumanMessage
from graph import graph
log.info("Agent ready.")

SARVAM_KEY  = os.getenv("SARVAM_API_KEY", "")
SARVAM_BASE = "https://api.sarvam.ai"

SUPPORTED_LANGUAGES = {
    "en-IN": "English", "hi-IN": "Hindi",   "te-IN": "Telugu",
    "ta-IN": "Tamil",   "kn-IN": "Kannada", "ml-IN": "Malayalam",
    "mr-IN": "Marathi", "bn-IN": "Bengali", "gu-IN": "Gujarati",
    "pa-IN": "Punjabi", "od-IN": "Odia",
}

app = FastAPI(title="JanMitra API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    user_id: str | None = None
    detected_language: str | None = None

class TranslateRequest(BaseModel):
    text: str; source_language: str; target_language: str

class TTSRequest(BaseModel):
    text: str; language: str = "en-IN"

class FeedbackRequest(BaseModel):
    session_id: str; message_id: str; rating: int; comment: str = ""

def sarvam_headers():
    return {"api-subscription-key": SARVAM_KEY, "Content-Type": "application/json"}

async def sarvam_detect_language(text: str) -> str:
    if not SARVAM_KEY: return "en-IN"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(f"{SARVAM_BASE}/text-lid",
                headers=sarvam_headers(), json={"input": text})
            r.raise_for_status()
            return r.json().get("language_code", "en-IN")
    except Exception as e:
        log.warning(f"Language detection failed: {e}"); return "en-IN"

async def sarvam_translate(text: str, src: str, tgt: str) -> str:
    if not SARVAM_KEY or src == tgt: return text
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(f"{SARVAM_BASE}/translate",
                headers=sarvam_headers(),
                json={"input": text, "source_language_code": src,
                      "target_language_code": tgt, "speaker_gender": "Female",
                      "mode": "formal", "enable_preprocessing": True})
            r.raise_for_status()
            return r.json().get("translated_text", text)
    except Exception as e:
        log.warning(f"Translation failed: {e}"); return text

def _convert_to_wav(audio_bytes: bytes, src_mime: str):
    """
    Attempt to convert browser-recorded audio (webm/ogg/mp4) to WAV using ffmpeg.
    saarika:v2.5 accepts WebM/OGG/MP4 directly, so this is best-effort only.

    Returns (audio_bytes, filename, content_type).
    Falls back to the original bytes + mime if ffmpeg is unavailable.
    """
    import subprocess, tempfile, os as _os
    ext_map = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4", "audio/mpeg": "mp3"}
    base_mime = src_mime.split(";")[0].strip()
    src_ext = ext_map.get(base_mime, "webm")
    orig_filename = f"audio.{src_ext}"
    orig_ct = base_mime if base_mime else "audio/webm"

    try:
        with tempfile.NamedTemporaryFile(suffix=f".{src_ext}", delete=False) as src_f:
            src_f.write(audio_bytes)
            src_path = src_f.name
        wav_path = src_path.replace(f".{src_ext}", ".wav")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", src_path, "-ar", "16000", "-ac", "1",
             "-sample_fmt", "s16", wav_path],
            capture_output=True, timeout=30
        )
        if result.returncode == 0 and _os.path.exists(wav_path):
            with open(wav_path, "rb") as f:
                wav_bytes = f.read()
            _os.unlink(src_path)
            _os.unlink(wav_path)
            log.info(f"Audio converted {src_ext}->wav ({len(wav_bytes)} bytes)")
            return wav_bytes, "audio.wav", "audio/wav"
        else:
            log.warning(f"ffmpeg conversion failed: {result.stderr.decode()[:200]} — sending original {src_ext}")
            _os.unlink(src_path)
            return audio_bytes, orig_filename, orig_ct
    except FileNotFoundError:
        # ffmpeg not installed — saarika:v2.5 handles WebM/OGG/MP4 natively
        log.info(f"ffmpeg not found — sending {src_ext} directly (saarika:v2.5 supports it natively)")
        return audio_bytes, orig_filename, orig_ct
    except Exception as e:
        log.warning(f"Audio conversion error: {e} — sending original {src_ext}")
        return audio_bytes, orig_filename, orig_ct


async def sarvam_stt(audio_bytes: bytes, language: str = "hi-IN",
                     src_mime: str = "audio/webm") -> str:
    if not SARVAM_KEY:
        log.error("SARVAM_API_KEY is not set in environment! STT will not work.")
        return ""
    if not audio_bytes:
        log.warning("STT called with empty audio bytes")
        return ""

    # saarika:v2.5 supports WebM/OGG/MP4 natively.
    # Try ffmpeg conversion to WAV for best quality; fall back gracefully.
    needs_conversion = any(src_mime.startswith(m) for m in ("audio/webm", "audio/ogg", "audio/mp4"))
    if needs_conversion:
        audio_bytes, filename, content_type = _convert_to_wav(audio_bytes, src_mime)
    else:
        filename, content_type = "audio.wav", "audio/wav"

    log.info(f"Sending {len(audio_bytes)} bytes to Sarvam STT, lang={language}")
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                f"{SARVAM_BASE}/speech-to-text",
                headers={"api-subscription-key": SARVAM_KEY},
                files={"file": (filename, audio_bytes, content_type)},
                data={"language_code": language, "model": "saarika:v2.5"},
            )
            log.info(f"Sarvam STT response status={r.status_code}")
            if not r.is_success:
                log.error(f"Sarvam STT error body: {r.text[:300]}")
            r.raise_for_status()
            transcript = r.json().get("transcript", "")
            log.info(f"Transcript: '{transcript[:80]}'")
            return transcript
    except Exception as e:
        log.error(f"STT failed: {e}")
        return ""

async def sarvam_tts(text: str, language: str = "en-IN") -> str:
    if not SARVAM_KEY: return ""
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(f"{SARVAM_BASE}/text-to-speech",
                headers=sarvam_headers(),
                json={
                    "text": text[:1500],          # single string, NOT a list
                    "target_language_code": language,
                    "speaker": "anushka",          # valid bulbul:v2 voices:
                                                   # anushka manisha vidya arya
                                                   # abhilash karun hitesh
                    "pitch": 0,
                    "pace": 1.0,
                    "loudness": 1.5,
                    "enable_preprocessing": True,
                    "model": "bulbul:v2",
                })
            r.raise_for_status()
            audios = r.json().get("audios", [])
            return audios[0] if audios else ""
    except Exception as e:
        log.warning(f"TTS failed: {e}"); return ""

@app.get("/")
async def serve_frontend():
    index = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index): return FileResponse(index)
    return JSONResponse({"message": "JanMitra API running."})

@app.get("/health")
def health(): return {"status": "ok", "agent": "ready"}

@app.get("/languages")
def languages(): return SUPPORTED_LANGUAGES

@app.post("/chat")
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    user_id    = req.user_id or "anonymous"
    message    = req.message.strip()
    if not message: raise HTTPException(400, "Empty message")

    detected_lang = req.detected_language or 'en-IN'
    log.info(f"user={user_id} lang={detected_lang} msg={message[:60]}")

    english_query = message
    if detected_lang != "en-IN":
        english_query = await sarvam_translate(message, detected_lang, "en-IN")

    config = {"configurable": {"thread_id": session_id}}
    try:
        result = graph.invoke({
            "messages": [HumanMessage(content=english_query)],
            "query": english_query, "memory_context": "",
            "kb_context": "", "response": "",
            "actor_id": user_id, "session_id": session_id,
        }, config=config)
        english_response = result.get("response", "I could not process your request.")
    except Exception as e:
        log.exception("Agent error")
        english_response = "I'm sorry, I encountered an error. Please try again."

    final_response = english_response
    if detected_lang != "en-IN":
        final_response = await sarvam_translate(english_response, "en-IN", detected_lang)

    audio_b64 = await sarvam_tts(final_response, detected_lang)
    return {
        "message_id": str(uuid.uuid4())[:8], "session_id": session_id,
        "response": final_response, "response_en": english_response,
        "detected_lang": detected_lang,
        "lang_name": SUPPORTED_LANGUAGES.get(detected_lang, "English"),
        "audio_base64": audio_b64,
    }

@app.post("/voice")
async def voice_input(audio: UploadFile = File(...),
    language: str = "hi-IN", session_id: str = None, user_id: str = None):
    audio_bytes = await audio.read()
    src_mime    = audio.content_type or "audio/webm"
    log.info(f"Voice upload: filename={audio.filename} content_type={src_mime} size={len(audio_bytes)}")
    transcript  = await sarvam_stt(audio_bytes, language, src_mime=src_mime)
    if not transcript: raise HTTPException(422, "Could not transcribe audio.")
    req = ChatRequest(message=transcript,
        session_id=session_id or str(uuid.uuid4()),
        user_id=user_id or "anonymous", detected_language=language)
    result = await chat(req)
    result["transcript"] = transcript
    return result

@app.post("/translate")
async def translate(req: TranslateRequest):
    return {"translated_text": await sarvam_translate(req.text, req.source_language, req.target_language)}

@app.post("/tts")
async def tts(req: TTSRequest):
    return {"audio_base64": await sarvam_tts(req.text, req.language)}

@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    log.info(f"FEEDBACK session={req.session_id} msg={req.message_id} rating={req.rating}")
    return {"status": "recorded", "message_id": req.message_id}

@app.get("/quick-actions")
def quick_actions():
    return [
        {"id": "pm_kisan",    "label": "PM-KISAN Eligibility",  "query": "Am I eligible for PM-KISAN scheme?"},
        {"id": "ration",      "label": "Ration Card Status",     "query": "How do I check my ration card status?"},
        {"id": "grievance",   "label": "File a Grievance",       "query": "I want to file a grievance against the water department"},
        {"id": "ayushman",    "label": "Ayushman Bharat",        "query": "What is Ayushman Bharat and how do I apply?"},
        {"id": "appointment", "label": "Book Appointment",       "query": "I want to book an appointment for Aadhaar update"},
        {"id": "pension",     "label": "Old Age Pension",        "query": "Tell me about old age pension schemes"},
    ]
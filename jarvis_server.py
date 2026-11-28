import io
import os
import json
import socket
import base64
import asyncio
import tempfile
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import ollama
from bs4 import BeautifulSoup
from ddgs import DDGS
from faster_whisper import WhisperModel
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# ---------------- CONFIGURATION ----------------
MODEL_NAME = "llama3.2:3b"   # Or "llama3.2:3b"
WHISPER_SIZE = "base.en"    # "tiny.en", "base.en", "small.en"
KOKORO_VOICE = "hf_alpha"  # seductive Indian female voice
# -----------------------------------------------

app = FastAPI()
Path("static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

print("[INIT] Loading offline Whisper STT model...")
stt_model = WhisperModel(WHISPER_SIZE, device="auto", compute_type="int8")

kokoro_tts = None
if Path("kokoro-v1.0.onnx").exists() and Path("voices-v1.0.bin").exists():
    from kokoro_onnx import Kokoro
    print("[INIT] Loading offline Kokoro-82M TTS (hf_alpha)...")
    kokoro_tts = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
else:
    print("[INIT] Kokoro weights not found; using pyttsx3 offline fallback.")
    import pyttsx3


def check_internet(host="1.1.1.1", port=53, timeout=1.5) -> bool:
    try:
        socket.setdefaulttimeout(timeout)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.connect((host, port))
        return True
    except OSError:
        return False


# ---------------- INTERNET TOOLS ----------------
def search_internet(query: str, max_results: int = 5) -> str:
    """Search the internet using DuckDuckGo/metasearch and return snippets + URLs."""
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "No search results found."
        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(
                f"{i}. {r.get('title', 'No Title')}\n"
                f"   URL: {r.get('href', '')}\n"
                f"   Summary: {r.get('body', '')}"
            )
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search error: {e}"


def surf_webpage(url: str) -> str:
    """Visit a URL, strip clutter, and read the webpage content."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        with httpx.Client(follow_redirects=True, timeout=10.0, headers=headers) as client:
            resp = client.get(url)
            resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:6000] if text else "Page contained no readable text."
    except Exception as e:
        return f"Could not surf {url}: {e}"


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_internet",
            "description": "Search the internet for current events, facts, news, prices, or URLs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "surf_webpage",
            "description": "Open and read the full text of a specific webpage URL found from search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full https:// URL to visit"}
                },
                "required": ["url"],
            },
        },
    },
]


def synthesize_speech_b64(text: str) -> str:
    """Generate offline speech audio and return base64-encoded WAV."""
    clean_text = text.replace("*", "").replace("#", "").strip()
    if not clean_text:
        return ""

    if kokoro_tts:
        samples, sample_rate = kokoro_tts.create(clean_text, voice=KOKORO_VOICE, speed=1.05)
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    else:
        # Offline fallback via pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        engine.save_to_file(clean_text, tmp_path)
        engine.runAndWait()
        data = Path(tmp_path).read_bytes()
        os.remove(tmp_path)
        return base64.b64encode(data).decode("utf-8")


def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    """Offline Speech-to-Text via faster-whisper."""
    segments, _ = stt_model.transcribe(io.BytesIO(audio_bytes), beam_size=5)
    return " ".join(seg.text.strip() for seg in segments).strip()


async def run_jarvis_agent(messages: list, ws: WebSocket) -> str:
    online = check_internet()
    await ws.send_json({"type": "network", "online": online})

    system_prompt = (
        "You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), Tony Stark's AI assistant. "
        "Speak with calm British wit, precision, and conciseness. Address the user as 'Sir' or 'Ma'am' naturally, "
        "not excessively. Keep spoken responses clear and conversational unless detail is requested. "
        + (
            "Internet access is ONLINE. Use search_internet and surf_webpage whenever current data or web verification is needed."
            if online
            else "Internet access is currently OFFLINE. Rely strictly on your local offline knowledge and inform the user if live web data is unavailable."
        )
    )

    full_messages = [{"role": "system", "content": system_prompt}] + messages
    tools = TOOLS_SCHEMA if online else None

    # Allow up to 4 tool-calling steps (e.g., Search -> Surf -> Answer)
    for _ in range(4):
        response = await asyncio.to_thread(
            ollama.chat, model=MODEL_NAME, messages=full_messages, tools=tools
        )
        msg = response.message
        full_messages.append(msg)

        if not msg.tool_calls:
            return msg.content or ""

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            args = tc.function.arguments
            if isinstance(args, str):
                args = json.loads(args)

            if fn_name == "search_internet":
                q = args.get("query", "")
                await ws.send_json({"type": "status", "state": "surfing", "detail": f"Searching web: {q}"})
                result = await asyncio.to_thread(search_internet, q)
            elif fn_name == "surf_webpage":
                u = args.get("url", "")
                await ws.send_json({"type": "status", "state": "surfing", "detail": f"Surfing: {u}"})
                result = await asyncio.to_thread(surf_webpage, u)
            else:
                result = "Unknown tool."

            full_messages.append({"role": "tool", "content": result})

    return "Apologies, I encountered a loop while gathering that information."


@app.get("/")
async def get_ui():
    return HTMLResponse(Path("static/index.html").read_text(encoding="utf-8"))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    history = []
    await ws.send_json({"type": "network", "online": check_internet()})

    try:
        while True:
            raw = await ws.receive_text()
            payload = json.loads(raw)

            user_text = ""
            if payload.get("type") == "audio":
                await ws.send_json({"type": "status", "state": "thinking", "detail": "Transcribing voice..."})
                audio_bytes = base64.b64decode(payload["data"])
                user_text = await asyncio.to_thread(transcribe_audio_bytes, audio_bytes)
                if not user_text:
                    await ws.send_json({"type": "status", "state": "idle", "detail": "Didn't catch that."})
                    continue
                await ws.send_json({"type": "transcript", "text": user_text})
            elif payload.get("type") == "text":
                user_text = payload.get("text", "").strip()

            if not user_text:
                continue

            history.append({"role": "user", "content": user_text})
            history = history[-16:]  # Keep recent context

            await ws.send_json({"type": "status", "state": "thinking", "detail": "Processing..."})
            reply = await run_jarvis_agent(history, ws)
            history.append({"role": "assistant", "content": reply})

            await ws.send_json({"type": "status", "state": "speaking", "detail": "Synthesizing audio..."})
            audio_b64 = await asyncio.to_thread(synthesize_speech_b64, reply)

            await ws.send_json({
                "type": "response",
                "text": reply,
                "audio": audio_b64,
            })

    except WebSocketDisconnect:
        pass
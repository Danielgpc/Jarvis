"""
JARVIS main entry point

Run this file with:
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload

To use the API provided by this file use the tui.py script.
This file communicates with Ollama and provides the tools for the model.
"""


import os
import json
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from functions import TOOLS, run_function

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")

SYSTEM_PROMPT = """
You are JARVIS, a helpful personal assistant.
You can answer normally or use the functions provided to you.
Only call a function when it is useful for the user's request.
Don't spend too much time reasoning respond to the userr as quickly as possible.
"""


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_name: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = Field(default_factory=list)


app = FastAPI(title="JARVIS Minimal API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:1420",
        "http://127.0.0.1:1420",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def format_event(event_type: str, content: str) -> str:
    return json.dumps({"type": event_type, "content": content}, ensure_ascii=False) + "\n"


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            response.raise_for_status()
        return {"ok": True, "model": OLLAMA_MODEL}
    except httpx.HTTPError:
        return {"ok": False, "model": OLLAMA_MODEL}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [
        item.model_dump(exclude_none=True)
        for item in request.history
    ]
    messages.append({"role": "user", "content": request.message})

    async def event_stream():
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                for _ in range(8):
                    full_content = ""
                    tool_calls = []

                    async with client.stream(
                        "POST",
                        f"{OLLAMA_URL}/api/chat",
                        json={
                            "model": OLLAMA_MODEL,
                            "messages": messages,
                            "tools": TOOLS,
                            "stream": True,
                        },
                    ) as response:
                        if response.status_code != 200:
                            error_text = await response.aread()
                            yield format_event("error", f"Ollama error: {error_text.decode()}")
                            return

                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            chunk = json.loads(line)
                            msg = chunk.get("message", {})

                            if thinking := msg.get("thinking"):
                                yield format_event("thinking", thinking)

                            if content := msg.get("content"):
                                full_content += content
                                yield format_event("token", content)

                            if calls := msg.get("tool_calls"):
                                tool_calls.extend(calls)

                    assistant_message = {
                        "role": "assistant", "content": full_content}
                    if tool_calls:
                        assistant_message["tool_calls"] = tool_calls
                    messages.append(assistant_message)

                    if not tool_calls:
                        return

                    for call in tool_calls:
                        function = call["function"]
                        name = function["name"]
                        arguments = function.get("arguments", {})

                        yield format_event("tool", f"Running {name}({arguments})...")
                        result = run_function(name, arguments)
                        yield format_event("tool_result", f"{name} returned: {result}")

                        messages.append({
                            "role": "tool",
                            "tool_name": name,
                            "content": json.dumps(result, ensure_ascii=False),
                        })

            yield format_event("error", "Reached the function-call limit before finishing.")

        except httpx.ConnectError:
            yield format_event("error", "Could not connect to Ollama. Is Ollama running?")
        except Exception as error:
            yield format_event("error", str(error))

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")

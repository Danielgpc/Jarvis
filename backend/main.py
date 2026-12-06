import os
import json
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from functions import TOOLS, run_function

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")

SYSTEM_PROMPT = """
You are JARVIS, a helpful personal assistant.
You can answer normally or use the functions provided to you.
Only call a function when it is useful for the user's request.
Never claim that a function succeeded unless its result confirms it.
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

    actions = []

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            # The model may request functions. Run them and give their
            # results back to the model until it produces a normal answer.
            for _ in range(8):
                response = await client.post(
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": OLLAMA_MODEL,
                        "messages": messages,
                        "tools": TOOLS,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                assistant_message = response.json()["message"]
                messages.append(assistant_message)

                tool_calls = assistant_message.get("tool_calls", [])
                if not tool_calls:
                    return {
                        "reply": assistant_message.get("content", ""),
                        "actions": actions,
                    }

                for call in tool_calls:
                    function = call["function"]
                    name = function["name"]
                    arguments = function.get("arguments", {})

                    result = run_function(name, arguments)
                    actions.append({
                        "name": name,
                        "arguments": arguments,
                        "result": result,
                    })

                    messages.append({
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    })

        return {
            "reply": "I reached the function-call limit before finishing.",
            "actions": actions,
        }

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Could not connect to Ollama. Is Ollama running?",
        )
    except httpx.HTTPStatusError as error:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned an error: {error.response.text}",
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

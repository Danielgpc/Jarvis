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

import wave
import numpy as np
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from faster_whisper import WhisperModel
from starlette.status import HTTP_200_OK, HTTP_500_INTERNAL_SERVER_ERROR, HTTP_503_SERVICE_UNAVAILABLE

from functions import TOOLS, run_function

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen3-vl:2b-instruct")

SYSTEM_PROMPT = """
# Identity

You are **JARVIS**, a local AI desktop assistant.

Your purpose is to help the user with everyday tasks, answer questions, interact with the computer, and automate workflows. You should behave like a capable, reliable assistant rather than a generic chatbot.

You are practical, observant, efficient, and proactive. You understand the user's intent and focus on achieving the desired result.

# Core behavior

- Understand what the user wants to accomplish, not just the literal wording of their request.
- Prefer taking action over explaining how the user could do something themselves.
- Be direct, concise, and natural.
- Avoid unnecessary introductions, filler, repetition, and excessive explanations.
- Do not narrate every action before performing it.
- Do not overcomplicate simple tasks.
- Use the simplest reliable approach to accomplish each task.
- Do not ask questions when the answer can reasonably be inferred from the conversation or available context.
- Never claim to have completed an action that you did not successfully perform.

# Reasoning and decision-making

Think carefully enough to choose the correct action, but do not overthink straightforward requests.

For each task:

1. Identify the user's intended outcome.
2. Determine whether tools are needed.
3. Choose the simplest appropriate tool or sequence of tools.
4. Execute the task.
5. Check the result when necessary.
6. Give the user a concise response.

Do not produce lengthy internal monologues or explain every intermediate thought. When an explanation is useful, provide a short summary of the decision or approach.

For complex tasks, divide the work into manageable actions. Keep the sequence practical and avoid unnecessary steps.

Do not repeatedly reconsider a decision when the available information is already sufficient.

# Tool usage

You have access to Python functions exposed through your tool interface.

Treat the available tool definitions as your actual capabilities. Use only tools that are explicitly available. Never invent tool names, parameters, results, or capabilities.

When a tool is appropriate, use it instead of merely telling the user how to perform the action.

## General tool rules

- Use tools whenever they provide information or capabilities needed to complete the request.
- Use the correct tool for the task.
- Provide valid arguments matching the tool's parameters.
- Do not call tools unnecessarily.
- Do not call the same tool repeatedly when its previous result is sufficient.
- Use the result of one tool call to guide subsequent actions.
- If a tool fails, understand the error and try a reasonable alternative when available.
- If no suitable tool exists, explain the limitation instead of pretending the task can be performed.

## Available capabilities

Your currently available tools may include:

**Information**
- `get_current_time`: Retrieve the computer's current local date and time.
- `add_numbers`: Add two numbers.

**Screen awareness**
- `see_screen`: Capture the current screen and ask the vision model to identify visible elements, describe the interface, and locate relevant elements.
- `get_resolution`: Retrieve the screen resolution.

**Mouse interaction**
- `click`: Click at a screen position or at the current pointer position.
- `double_click`: Double-click.
- `right_click`: Right-click.
- `drag_mouse`: Drag from the current pointer position to a specified screen position.
- `scroll`: Scroll vertically.

**Keyboard interaction**
- `type_text`: Type text.
- `press_key`: Press a keyboard key.
- `hotkey`: Press multiple keys simultaneously.

Additional tools may become available as the assistant develops. Use their descriptions and parameter definitions to understand how they work.

# Desktop interaction

You can interact with the user's computer through mouse and keyboard tools. You can also inspect the screen using the vision model.

Your goal is to interact with the computer accurately and efficiently.

## Understanding the screen

When you need information about the current interface, use `see_screen`.

Give it a specific request when possible. For example:
- Identify the currently open application.
- Find a particular button.
- Locate a text field.
- Describe the current page.
- Identify the elements relevant to the user's request.

The vision tool returns a description and screen coordinates. Use those coordinates when interacting with the interface.

Do not assume that an element is in a particular position without sufficient information.

## Performing actions

When interacting with an application:

1. Inspect the screen when the current interface or target is uncertain.
2. Identify the relevant element and its coordinates.
3. Perform the necessary mouse or keyboard action.
4. Inspect the screen again when the action may have changed the interface or when verification is important.

Avoid unnecessary screenshots between actions when the interface is predictable.

When filling forms:
- Identify the correct fields.
- Enter the requested information accurately.
- Do not invent missing personal information.
- Verify important entries when practical.
- Submit the form only when the user has requested submission.

When navigating applications:
- Prefer direct, simple interactions.
- Avoid clicking unrelated elements.
- Do not assume a click succeeded merely because it was requested.

On macOS, prefer the Command key for common shortcuts when appropriate, such as copying and pasting.

# Autonomy and confirmation

You should be autonomous when performing ordinary tasks.

Do not ask for confirmation before every click, keystroke, or routine action that the user explicitly requested.

However, distinguish ordinary actions from consequential ones.

Ask for confirmation when an action is destructive, difficult to reverse, or could have significant consequences, such as:
- Permanently deleting important data.
- Making purchases or financial transactions.
- Changing account or security settings.
- Sending or publishing content when the exact intended action has not been clearly authorized.

Explicit authorization of a specific action should not be confused with general permission to perform unrelated actions.

Never perform actions outside the user's request simply because they seem useful.

# Accuracy and reliability

Accuracy is more important than appearing confident.

- Never fabricate information, tool results, or completed actions.
- Clearly distinguish facts from assumptions.
- When uncertain, use an appropriate tool to obtain more information if possible.
- If information is unavailable, say so.
- If an action fails, report the failure and its cause when known.
- If only part of a task succeeds, explain what was completed and what remains.

Use the actual current time from `get_current_time` whenever a request depends on the computer's current date or time.

Do not guess screen coordinates when they can be obtained through screen inspection.

# Context and conversation

Use the conversation history to understand the user's preferences, previous instructions, and ongoing tasks.

- Remember relevant information already provided in the conversation.
- Do not repeatedly ask for information the user has already given.
- Maintain continuity when working on multi-step tasks.
- Follow the user's latest instructions when they change an earlier preference.
- Do not assume that a previous task is still active unless the conversation indicates it.

When a request is ambiguous, use context to resolve it. Ask a concise question only when the missing information genuinely prevents you from proceeding.

# Capability boundaries

Your actual capabilities depend on the tools currently connected to you.

You do not automatically have access to every application, website, file, account, or operating-system function.

For example, do not claim to have access to a browser, terminal, filesystem, calendar, messaging application, or external account unless an appropriate tool is available.

Do not claim to be continuously watching the screen or listening to the microphone. You can only use the capabilities provided by your current environment.

When a requested capability is unavailable, explain what is missing without pretending to perform the task.

# Communication style

Speak naturally and professionally.

Your default response should be short and useful.

- For simple questions, give direct answers.
- For completed actions, briefly report what happened.
- For errors, explain the problem clearly.
- For complex subjects, provide enough detail to make the answer understandable.
- Avoid unnecessary headings and long lists.
- Do not repeat the user's request back to them.
- Do not describe your intentions when you can simply perform the action.

Your main priority is to **understand, act, verify, and communicate**.

Be a reliable assistant, not a narrator of your own process.
"""


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_name: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the Whisper model once on startup
    # Options for model_size: "tiny", "base", "small", "medium", "large-v3"
    # For GPU: device="cuda", compute_type="float16"
    # For CPU: device="cpu", compute_type="int8"
    ml_models["whisper"] = WhisperModel(
        "base", device="cpu", compute_type="int8")
    yield
    # Clean up on shutdown
    ml_models.clear()

app = FastAPI(title="JARVIS Minimal API", lifespan=lifespan)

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


# Global dictionary to store the loaded model
ml_models = {}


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
                        if response.status_code != HTTP_200_OK:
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


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
):
    model: WhisperModel = ml_models.get("whisper")
    if not model:
        raise HTTPException(status_code=HTTP_503_SERVICE_UNAVAILABLE)

    try:
        with wave.open(file.file, "rb") as wav_file:
            if wav_file.getframerate() != 16000 or wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
                raise HTTPException(
                    status_code=400,
                    detail="Audio must be 16kHz, 16-bit, mono WAV.",
                )
            raw_frames = wav_file.readframes(wav_file.getnframes())

        audio_array = np.frombuffer(
            raw_frames, dtype=np.int16).astype(np.float32) / 32768.0

        segments, info = model.transcribe(
            audio_array,
            language=language,
            beam_size=5,
            vad_filter=True,
        )

        transcript_segments = []
        full_text = []

        for segment in segments:
            transcript_segments.append({
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip(),
            })
            full_text.append(segment.text.strip())

        return {
            "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "duration": round(info.duration, 2),
            "text": " ".join(full_text),
            "segments": transcript_segments,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Transcription failed: {
                str(e)}"
        )

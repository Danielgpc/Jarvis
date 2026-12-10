"""
JARVIS terminal interface.

Run this file alongside main.py:
    python tui.py

The interface communicates with the existing FastAPI backend.
It does not call Ollama or execute tools directly.
"""

import json
import io
import wave

import httpx
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

import queue
import numpy as np
import sounddevice as sd


API_URL = "http://127.0.0.1:8000"
CHAT_ENDPOINT = f"{API_URL}/api/chat"
HEALTH_ENDPOINT = f"{API_URL}/health"
TRANSCRIBE_ENDPOINT = f"{API_URL}/api/transcribe"

# ANSI colors make the terminal output easier to read.
RESET = "\033[0m"
BOLD = "\033[1m"
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
GRAY = "\033[90m"

console = Console()


def print_banner():
    """Display the JARVIS startup banner."""
    print(f"\n{BLUE}{BOLD}J.A.R.V.I.S{RESET}")
    print(f"{GRAY}Local AI assistant · Terminal interface{RESET}")
    print(f"{GRAY}Type /help to see available commands.{RESET}\n")


def check_backend():
    """Check whether the FastAPI backend is reachable."""
    try:
        response = httpx.get(HEALTH_ENDPOINT, timeout=5)
        response.raise_for_status()
        data = response.json()

        if data.get("ok"):
            print(f"{GREEN}Backend connected · Model: {
                  data.get('model', 'unknown')}{RESET}\n")
        else:
            print(
                f"{YELLOW}Backend is running, but Ollama may be unavailable.{RESET}\n")

    except httpx.HTTPError:
        print(f"{RED}Could not connect to the JARVIS backend.{RESET}")
        print(f"Make sure FastAPI is running at {API_URL}.")
        print("Start it with: uvicorn main:app --host 127.0.0.1 --port 8000 --reload\n")
        return False

    return True


def send_message(message, history, show_thinking=True):
    """
    Send a message to FastAPI and display its streamed response.

    The backend sends one JSON event per line. Events can contain
    thinking text, response tokens, tool logs, or errors.
    """
    payload = {
        "message": message,
        "history": history,
    }

    assistant_content = ""
    thinking_started = False
    response_started = False
    live = None

    print(f"\n{GREEN}{BOLD}JARVIS{RESET}")

    try:
        with httpx.stream(
            "POST",
            CHAT_ENDPOINT,
            json=payload,
            timeout=120,
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                if not line.strip():
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"\n{RED}Received an invalid event from the backend.{RESET}")
                    continue

                event_type = event.get("type")
                content = event.get("content", "")

                if event_type == "thinking":
                    if show_thinking:
                        if not thinking_started:
                            print(f"\n{GRAY}Thinking:{RESET}")
                            thinking_started = True

                        print(f"{GRAY}{content}{RESET}", end="", flush=True)

                elif event_type == "token":
                    if thinking_started and not response_started:
                        print("\n")

                    if not response_started:
                        print(f"\n{GREEN}Response:{RESET}")
                        response_started = True
                        live = Live(Text(""), console=console,
                                    auto_refresh=False)
                        live.start()

                    # print(content, end="", flush=True)
                    assistant_content += content
                    live.update(Text(assistant_content))
                    live.refresh()

                elif event_type == "tool":
                    if live is not None:
                        live.stop()
                    print(f"\n{YELLOW}⚙ {content}{RESET}", flush=True)

                elif event_type == "tool_result":
                    print(f"{GRAY}  {content}{RESET}", flush=True)

                elif event_type == "error":
                    print(f"\n{RED}Error: {content}{RESET}", flush=True)

            if live is not None and assistant_content:
                live.update(Markdown(assistant_content))
                live.refresh()

        if not assistant_content and not response_started:
            print(f"{GRAY}(No response text was returned.){RESET}")

        print("\n")

    except httpx.HTTPStatusError as error:
        print(f"\n{RED}Backend returned HTTP {
              error.response.status_code}.{RESET}")
        try:
            print(error.response.text)
        except Exception:
            pass

    except httpx.ConnectError:
        print(f"\n{RED}Could not connect to the backend at {API_URL}.{RESET}")

    except httpx.TimeoutException:
        print(f"\n{RED}The request timed out.{RESET}")

    except httpx.HTTPError as error:
        print(f"\n{RED}Network error: {error}{RESET}")

    except KeyboardInterrupt:
        print(f"\n{YELLOW}Request interrupted.{RESET}")

    finally:
        if live is not None:
            live.stop()

    return assistant_content


def record_audio():
    def callback(indata, frames, time, status):
        if status:
            print(status)
        q.put(indata.copy())

    chunks = []
    samplerate = 16000
    channels = 1
    q = queue.Queue()

    with sd.InputStream(
        samplerate=samplerate, channels=channels, dtype="float32",
        callback=callback
    ):
        input("Recording... Press Enter to stop.")

    audio = None
    # Drain everything collected in the queue after the stream closes
    chunks = []
    while not q.empty():
        chunks.append(q.get())

    audio = (
        np.concatenate(chunks, axis=0)
        if chunks
        else np.empty((0, channels), dtype="float32")
    )

    print("Captured samples:", len(audio))

    audio_int16 = (np.clip(audio, -1.0, 1.0)
                   * 32767).astype(np.int16)

    if len(audio_int16) == 0:
        return None

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(audio_int16.tobytes())

    buffer.seek(0)

    return buffer
    # 1. Rercord the message
    # 2. Show message to user and requset confirm
    # 3. Send message back to server
    # 4. Show answer


def transcribe_audio(wav_buffer):
    try:
        response = httpx.post(TRANSCRIBE_ENDPOINT,
                              files={
                                  "file": ("voice.wav", wav_buffer, "audio/wav")},
                              timeout=60)
        response.raise_for_status()
        data = response.json()
        return data.get("text", "").strip()

    except httpx.HTTPStatusError as error:
        print(f"\n{RED}Backend returned HTTP {
              error.response.status_code}.{RESET}")
        try:
            print(error.response.text)
        except Exception:
            pass

    except httpx.ConnectError:
        print(f"\n{RED}Could not connect to the backend at {API_URL}.{RESET}")

    except httpx.TimeoutException:
        print(f"\n{RED}The request timed out.{RESET}")

    except httpx.HTTPError as error:
        print(f"\n{RED}Network error: {error}{RESET}")

    except KeyboardInterrupt:
        print(f"\n{YELLOW}Request interrupted.{RESET}")


def print_help():
    """Show the available terminal commands."""
    print(f"""
{BOLD}Available commands{RESET}

  /help       Show this help message
  /clear      Clear the conversation history
  /exit       Exit JARVIS
  /quit       Exit JARVIS
  /voice      Record the message

Anything else you type is sent to the AI.
""")


def main():
    """Run the terminal chat loop."""
    print_banner()

    if not check_backend():
        return

    # This list stores the conversation in the format expected by main.py.
    history = []

    while True:
        try:
            user_input = input(f"{BLUE}{BOLD}You > {RESET}").strip()

            if not user_input:
                continue

            command = user_input.lower()

            if command in ("/exit", "/quit"):
                print(f"\n{BLUE}JARVIS shutting down. Goodbye.{RESET}\n")
                break

            if command == "/help":
                print_help()
                continue

            if command == "/clear":
                history.clear()
                print(f"{YELLOW}Conversation history cleared.{RESET}\n")
                continue

            if command == "/voice":
                audio_buffer = record_audio()
                if audio_buffer is None:
                    continue

                text = transcribe_audio(audio_buffer)
                if not text:
                    continue
                print(f"{BLUE}{BOLD}You > {RESET} {text}")

                assistant_reply = send_message(text, history)
                history.append({
                    "role": "user",
                    "content": text,
                })

                if assistant_reply:
                    history.append({
                        "role": "assistant",
                        "content": assistant_reply,
                    })
                continue

            # Keep a copy of the previous history for this request.
            # The current message is sent separately in the request payload.
            assistant_reply = send_message(user_input, history)

            # Store both sides of the exchange for the next request.
            history.append({
                "role": "user",
                "content": user_input,
            })

            if assistant_reply:
                history.append({
                    "role": "assistant",
                    "content": assistant_reply,
                })

            while len(history) > 50:
                history.pop(0)

        except KeyboardInterrupt:
            print(f"\n\n{BLUE}JARVIS shutting down. Goodbye.{RESET}\n")
            break

        except EOFError:
            print(f"\n\n{BLUE}JARVIS shutting down. Goodbye.{RESET}\n")
            break


if __name__ == "__main__":
    main()

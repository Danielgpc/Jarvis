# JARVIS

JARVIS is a local AI assistant powered by Ollama. The project is currently focused on building and improving the Python backend before developing a full graphical frontend.

For now, a small Python terminal interface is used to communicate with the backend.

## Project architecture

```text
User
 |
 v
Python terminal interface (tui.py)
 |
 | HTTP requests / NDJSON streaming
 v
FastAPI backend (main.py)
 |
 +---- Ollama (local AI model)
 |
 +---- Function registry (functions.py)
        |
        +---- Python functions and tools
```

### Components

| File | Responsibility |
|---|---|
| `tui.py` | Terminal chat interface. Sends messages, displays streamed events, and keeps conversation history. |
| `main.py` | FastAPI server. Handles chat requests, communicates with Ollama, processes tool calls, and streams events. |
| `functions.py` | Contains Python functions that the AI can request through tool calling. |
| `.env` | Optional local configuration for the Ollama URL and model. |
| `requirements.txt` | Python dependencies. |

The terminal interface is only a client of the API. It does not communicate with Ollama directly and does not execute Python tools itself.

## Requirements

- Python 3.10 or newer
- Ollama installed and running
- A model available in Ollama
- The Python dependencies listed in `requirements.txt`

The current backend defaults to:

- Ollama URL: `http://localhost:11434`
- Model: `qwen3:4b`
- FastAPI address: `http://127.0.0.1:8000`

You can change the Ollama URL and model using environment variables.

## Installation

Open a terminal in the project directory.

### 1. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 2. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install and start Ollama

Install Ollama from:

https://ollama.com/download

Pull the default model:

```bash
ollama pull qwen3:4b
```

Make sure Ollama is running before sending messages to JARVIS.

If you want to use another model, set `OLLAMA_MODEL` before starting the backend. For example:

```bash
export OLLAMA_MODEL=qwen3:4b
```

## Running JARVIS

You need two terminal windows.

### Terminal 1 — Start the backend

Activate the virtual environment if it is not already active:

```bash
source .venv/bin/activate
```

Start FastAPI:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

The backend should now be available at:

- Health check: http://127.0.0.1:8000/health
- API documentation: http://127.0.0.1:8000/docs

### Terminal 2 — Start the terminal interface

Activate the same virtual environment:

```bash
source .venv/bin/activate
```

Run:

```bash
python tui.py
```

The terminal interface will check the backend connection and display the model configured in FastAPI.

## Terminal commands

| Command | Description |
|---|---|
| `/help` | Display available commands. |
| `/clear` | Clear the current conversation history. |
| `/exit` | Exit JARVIS. |
| `/quit` | Exit JARVIS. |

Any other input is sent to the AI.

## Streaming events

The backend streams newline-delimited JSON (NDJSON) events. The terminal interface reads and displays these events as they arrive.

| Event | Meaning |
|---|---|
| `thinking` | Text emitted in the model's thinking field, when available. |
| `token` | A piece of the assistant's response. |
| `tool` | A function the backend is about to execute. |
| `tool_result` | The result returned by a function. |
| `error` | An error reported by the backend. |

Thinking output is model-dependent. It may not be available for every model or every response.

## Adding Python functions

Custom functions are defined in `functions.py`.

The general process is:

1. Write the Python function.
2. Add a tool description and JSON parameter schema to `TOOLS`.
3. Add the function to the `FUNCTIONS` dictionary so the backend can execute it.

The model receives the tool descriptions. When it requests a tool, `main.py` calls `run_function()` and sends the result back to Ollama.

Function results must be JSON-serializable. Prefer returning strings, numbers, booleans, lists, dictionaries, or `None`, using JSON-compatible values inside those structures.

## Configuration

The backend reads these optional environment variables:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address. |
| `OLLAMA_MODEL` | `qwen3:4b` | Model used for chat. |

You can place them in a `.env` file in the backend's working directory:

```env
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b
```

## Current development focus

The current priority is the backend:

- Understand and improve the request flow between FastAPI and Ollama.
- Improve conversation handling.
- Add and test custom Python functions.
- Improve tool calling and error handling.
- Keep the API usable independently of the terminal interface.

The terminal interface is temporary. When the backend is ready, a graphical frontend can be developed separately and connected to the same API.

## Security notes

JARVIS can execute Python functions through its tool system. Be careful when adding functions that interact with files, applications, accounts, or the operating system.

Keep the API bound to `127.0.0.1` unless you have deliberately implemented the authentication and security controls needed for network access. Do not expose an unauthenticated agent API to the internet.

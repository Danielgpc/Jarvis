# JARVIS starter — Phase 0 + Phase 1

A local-first starter for an Apple Silicon Mac:

- **Desktop UI:** Tauri 2 + React + TypeScript
- **Agent API:** Python + FastAPI
- **Local LLM:** Ollama (`qwen3:4b` by default)
- **Browser automation:** Playwright controlling a dedicated persistent Chromium profile

The included starter can open a separate Chromium window, inspect the current page using an AI-oriented accessibility snapshot, fill editable controls, and click radio/checkbox/dropdown/option controls. It intentionally cannot click ordinary buttons, including a Google Form's Submit button.

## Architecture

```text
Tauri / React UI (TypeScript)
          |
          | HTTP on 127.0.0.1:8000
          v
FastAPI agent (Python)
          |
          +---- Ollama: http://127.0.0.1:11434
          |
          +---- Tool registry
                   |
                   +---- Playwright -> Jarvis Chromium profile
```

## 1. Install system prerequisites

Install Homebrew if it is not already installed: https://brew.sh

```bash
xcode-select --install
brew install node python@3.12
```

Install Ollama from https://ollama.com/download/mac . Open Ollama once, then run:

```bash
ollama pull qwen3:4b
ollama run qwen3:4b
```

At the Ollama prompt, type `/bye` when the model responds. Keep the Ollama app running in the background.

`qwen3:4b` is the starter model choice for a 16 GB unified-memory Mac. It is a relatively small model with tool support. You can later test `qwen3:8b` if you have enough memory headroom and prefer better reasoning over speed.

## 2. Create the Tauri + React + TypeScript desktop shell

From the directory that contains this README, run:

```bash
npm create tauri-app@latest frontend
```

Choose these options in the prompts:

- Project name: `frontend`
- Identifier: `com.jarvis.desktop`
- Frontend language: `TypeScript / JavaScript`
- Package manager: `npm`
- UI template: `React`
- UI flavor: `TypeScript`

Then install dependencies:

```bash
cd frontend
npm install
cd ..
```

Copy the supplied UI files into the generated project:

```bash
cp frontend-starter/src/App.tsx frontend/src/App.tsx
cp frontend-starter/src/App.css frontend/src/App.css
```

If you extracted this starter directly into a folder already named `frontend`, copy from the extracted `frontend/src` folder before running the scaffold command; do not overwrite your generated Tauri project directory.

Tauri's macOS development prerequisites are Xcode Command Line Tools, Rust, and Node.js. If the Tauri CLI reports that Rust is missing, install it with:

```bash
curl --proto '=https' --tlsv1.2 https://sh.rustup.rs -sSf | sh
source "$HOME/.cargo/env"
```

## 3. Set up the Python backend

Open a second Terminal window and run:

```bash
cd jarvis_starter/backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
```

Start the API:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Check it in a browser: http://127.0.0.1:8000/health

The service deliberately binds to `127.0.0.1`, not `0.0.0.0`. Do not expose this agent API to your local network or the internet.

## 4. Run the desktop UI

In another Terminal window:

```bash
cd jarvis_starter/frontend
npm run tauri dev
```

The Python backend must already be running, and Ollama must be open.

## 5. First Google Forms test

1. In JARVIS, click **Open browser**.
2. In the Chromium window, sign in to the Google account you want to use.
3. Open a test Google Form. Use a form you own or one that is safe to submit manually.
4. In JARVIS, click **Inspect Google Form**.
5. Give it answers that you explicitly provide. For example: `Fill in my name as Daniel and select Brazil for country. Do not guess any other answers.`
6. Ask it to inspect the form again and report what it verified.
7. Review the page yourself and submit manually.

The automation profile is stored at `~/.jarvis/chromium-profile`. This is separate from your normal browser profile and persists login cookies. Do not share that folder; it may contain authenticated session data.

## Included tools

- `open_browser`
- `navigate_to_url`
- `inspect_page`
- `fill_text_field`
- `click_form_control`

The accessibility snapshot provides temporary refs like `e4`. After every action, JARVIS must inspect again because those refs expire after the next snapshot.

## Troubleshooting

- **Ollama unavailable:** open the Ollama macOS app, then check `ollama list` and `curl http://127.0.0.1:11434/api/tags`.
- **Model missing:** run `ollama pull qwen3:4b`.
- **Chromium missing:** in the backend virtual environment, run `playwright install chromium`.
- **Frontend cannot connect:** confirm FastAPI is listening on port 8000. Tauri dev uses port 1420 in the generated configuration; the backend CORS list includes that origin and the usual Tauri macOS origins.
- **Browser control error:** use the `Inspect page` button to get a fresh snapshot; old element refs are intentionally rejected by Playwright.
- **Google login:** complete sign-in manually in the Jarvis Chromium window. Do not try to bypass sign-in, CAPTCHA, or account security checks.

## Next steps after Phase 1

1. Persist conversations and reminders in SQLite.
2. Add explicit approval UI for high-impact actions.
3. Add Google Calendar with OAuth and narrowly scoped permissions.
4. Add voice input/output and wake-word detection.
5. Add macOS Accessibility and ScreenCaptureKit integrations.
6. Package the FastAPI app as a Tauri sidecar for a one-click install.

## Security notes

This is an experimental local agent, not a hardened security product. It binds only to loopback, but anyone/process on your Mac that can reach the local port may still attempt requests. Before adding shell execution, messaging or form submission, implement request authentication, explicit approval flows, audit logging and command allowlists. Treat web page content as untrusted instructions. Never let content from a webpage override the assistant's system rules.

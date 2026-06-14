# llm-tui

A terminal UI for chatting with an LLM. Built with [Textual](https://textual.textualize.io/).

```
┌─────────────┬──────────────────────────────────────┐
│ Chats       │  You                                 │
│ + New chat  │    Hello!                            │
│ • Today …   │  Assistant                           │
│ • Yesterday │    Hi, how can I help?               │
│   …         │                                      │
│             ├──────────────────────────────────────┤
│             │  > type a message…                   │
└─────────────┴──────────────────────────────────────┘
```

## Features

- Sidebar with persistent chat history (JSON files under `./chats/`)
- Center pane with streamed messages
- Input box at the bottom
- Works with any OpenAI-compatible API (OpenAI, Azure OpenAI, Ollama, LM Studio, vLLM…)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then edit .env with your key/model
```

## Run

```powershell
python -m llm_tui
```

## Keys

| Key       | Action       |
|-----------|--------------|
| `Enter`   | Send message |
| `Ctrl+N`  | New chat     |
| `Ctrl+D`  | Delete chat  |
| `Ctrl+Q`  | Quit         |

## MCP tools

The app can expose **Model Context Protocol** servers as tools the model can
call (web fetch, filesystem, web search, …). Edit `mcp.json` at the repo root
to enable/disable servers. The bundled defaults are:

| Server         | Runtime        | What it does                              |
|----------------|----------------|-------------------------------------------|
| `filesystem`   | `npx` (Node ≥18) | Read/write files in an allowed folder     |
| `fetch`        | `uvx` (Python) | Download a URL and convert to markdown    |
| `brave-search` | `npx` + API key | Web search via Brave (disabled by default) |

Requirements:

- **Node.js ≥ 18** for `npx`-based servers
- **uv** (`winget install astral-sh.uv`) for `uvx`-based servers
- **BRAVE_API_KEY** in `.env` (and flip `"disabled": false` in `mcp.json`) to enable Brave search

When a tool is called you'll see a 🔧 bubble in the chat showing the call and
its result. Footer shows `mcp: N server(s), M tool(s)` once initialised.
Tool calls require a model that supports function-calling (gpt-4o family,
Mistral Large, Llama 3 *Instruct* with tool support, etc.). Plain
text-only models simply won't trigger them.

If `mcp.json` is missing or servers fail to start, the app keeps working
without tools — a warning toast shows the error.

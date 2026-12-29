# Turkey Bot

A LINE chatbot powered by LLM APIs (Google Gemini, OpenAI-compatible or Anthropic Claude).

## Features

- **Multi-API Support**: Switch between Gemini, OpenAI-compatible and Anthropic APIs via configuration
- **Model Fallback**: Automatically tries backup models if the primary fails
- **Conversation Memory**: Maintains conversation history per user/group (configurable limit)
- **Keyword Activation**: Only responds to messages starting with configured keywords
- **Taiwan-Localized**: Responds in casual Traditional Chinese (Taiwan)

<img width="750" height="1176" alt="Screenshot 2026-01-24 221339" src="https://github.com/user-attachments/assets/86a43c81-98a5-46df-899b-e2fc2668a758" />

## Project Structure

```
turkey_v2/
├── turkey/                 # Main package
│   ├── __init__.py
│   ├── config.py          # Configuration loading
│   ├── llm/               # LLM providers, only the API_FORMAT one is loaded
│   │   ├── common.py      # Shared system prompt
│   │   ├── gemini.py
│   │   ├── openai.py
│   │   └── anthropic.py
│   ├── tools.py           # The bot's own tools (Gemini)
│   ├── handlers.py        # LINE event handlers
│   └── main.py            # FastAPI application
├── config.yaml            # Application settings
├── .env                   # Secrets (not in git)
├── .env.example           # Example environment file
├── requirements.txt       # Python dependencies
├── run.py                 # Entry point
└── README.md

```

## Setup

### 1. Clone and Install

```bash
git clone https://github.com/fucheng-wang-tw/Turkey.git
cd Turkey

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit with your credentials
vim .env
```

Required environment variables:

- `LINE_CHANNEL_ACCESS_TOKEN` - From LINE Developers Console
- `LINE_CHANNEL_SECRET` - From LINE Developers Console
- `API_FORMAT` - `gemini`, `openai` or `anthropic`
- `GEMINI_API_KEY` - Required if using Gemini
- `OPENAI_API_KEY` - Required if using OpenAI format
- `OPENAI_BASE_URL` - Optional, for OpenAI-compatible endpoints
- `ANTHROPIC_API_KEY` - Required if using Anthropic format
- `ANTHROPIC_BASE_URL` - Optional, for Anthropic-compatible endpoints

### 3. Configure Application

Edit `config.yaml` to customize:

```yaml
# Conversation settings
max_history_length: 20

# Keywords that trigger the bot
keywords:
  - "欸"
  - "火雞"

# System prompt
system_prompt: |
  Your custom prompt here...

# LLM settings
temperature: 0.7

# Model lists (tried in order on failure)
gemini_models:
  - "gemini-2.5-flash-lite"
  - "gemini-2.0-flash"

openai_models:
  - "gpt-4o-mini"
  - "gpt-4o"

anthropic_models:
  - "claude-sonnet-5-6"
  - "claude-opus-5-6"
anthropic_effort: "medium"
anthropic_timeout: 50

# Logging
log_level: "warning"
log_file: "/var/log/turkey.log"
```

### 4. Run

```bash
# Development
python run.py

# Production (with uvicorn directly)
uvicorn turkey.main:app --host 0.0.0.0 --port 7777
```

## API Formats

### Gemini (Google GenAI)

```bash
API_FORMAT=gemini
GEMINI_API_KEY=your-api-key
```

### OpenAI

```bash
API_FORMAT=openai
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
```

### OpenAI-Compatible (Local LLMs, Azure, etc.)

```bash
API_FORMAT=openai
OPENAI_API_KEY=any-value
OPENAI_BASE_URL=http://localhost:11434/v1  # Ollama example
```

### Anthropic (Claude)

```bash
API_FORMAT=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Claude uses only the API's built-in web search and web fetch, so `TAVILY_API_KEY`
isn't needed. The bot's own tools (random pick, dice, calculator, exchange rate)
are for Gemini. Its tool rules are in `anthropic_tools_prompt` in `config.yaml`.
`temperature` is not sent, because the API rejects it.

### claude-api-sim (Claude subscription)

[claude-api-sim](https://github.com/fucheng-wang-tw/claude-api-sim) serves the
Anthropic Messages API locally:

```bash
API_FORMAT=anthropic
ANTHROPIC_BASE_URL=http://localhost:12000
ANTHROPIC_API_KEY=any-value  # its LOCAL_API_KEY, if set
```

## Logging

Logs are written to:
- File path configured in `config.yaml` (default: `/var/log/turkey.log`)
- `stderr` (console)

Log level is set by `log_level` in `config.yaml` (default `warning`) and can be
overridden with `LOG_LEVEL` in `.env` or the environment:

```bash
LOG_LEVEL=debug python run.py
```

- `error`: requests that failed (the user got `error_message`)
- `warning`: recovered problems (model fallback, tool failures)
- `info`: one summary line per reply, startup info
- `debug`: incoming LINE messages (`<-`), model attempts, tool calls, replies (`->`)

Third-party libraries (httpx, google_genai, uvicorn) stay at `warning` or above.

## LINE Webhook

Set your LINE webhook URL to:
```
https://your-domain.com/callback
```

The bot only responds to text messages starting with configured keywords (default: `欸`, `火雞`).

## License

MIT

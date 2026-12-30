# Turkey Bot

A LINE chatbot powered by LLM APIs (Google Gemini, OpenAI-compatible or Anthropic Claude).

## Features

- **Multi-API Support**: Switch between Gemini, OpenAI-compatible and Anthropic APIs via configuration
- **Model Fallback**: Automatically tries backup models if the primary fails
- **Chat Context**: Reads the recent conversation, with names, so it can follow the topic (configurable limits)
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
│   ├── interject.py       # When to join in without being called
│   ├── stickers.py        # Stickers added to replies
│   ├── tools.py           # The bot's own tools (Gemini)
│   ├── context.py         # Recent messages and the prompt built from them
│   ├── handlers.py        # LINE event handlers
│   └── main.py            # FastAPI application
├── tests/                 # Unit tests
├── config.yaml            # Application settings
├── .env                   # Secrets (not in git)
├── .env.example           # Example environment file
├── requirements.txt       # Python dependencies
├── run.py                 # Entry point
├── Dockerfile
├── docker-compose.yml     # The bot and its Cloudflare Tunnel
├── DEPLOY.md              # How to deploy with Docker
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
# Chat context
context_max_messages: 30
context_max_minutes: 60
context_max_images: 2
context_image_size: 1280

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

### Run with Docker and Cloudflare Tunnel

```bash
docker compose up -d --build
```

This needs a `TUNNEL_TOKEN` in `.env`. See [DEPLOY.md](DEPLOY.md) for the setup.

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
- File path configured in `config.yaml` (default: `/var/log/turkey.log`), or the
  `LOG_FILE` environment variable. Empty turns the file off, as the Docker image does
- `stderr` (console)

Log level is set by `log_level` in `config.yaml` (default `warning`) and can be
overridden with `LOG_LEVEL` in `.env` or the environment:

```bash
LOG_LEVEL=debug python run.py
```

- `error`: requests that failed (the user got `error_message`)
- `warning`: recovered problems (model fallback, tool failures)
- `info`: one summary line per reply, with the sticker and its score, startup info
- `debug`: incoming LINE messages (`<-`), the full prompt, model attempts, token usage,
  tool calls, replies (`->`). This writes the chat to the log, so use it only for testing

Third-party libraries (httpx, google_genai, uvicorn) stay at `warning` or above.

## LINE Webhook

Set your LINE webhook URL to:
```
https://your-domain.com/callback
```

The bot responds to text messages starting with configured keywords (default: `欸`, `火雞`),
and sometimes [joins in](#joining-in) by itself.

## Chat Context

The bot remembers recent messages in each chat, including those that don't call
it, and sends them to the LLM when someone does. Tell the group about this.

- Limits are `context_max_messages` and `context_max_minutes` in `config.yaml`.
- Messages are kept in memory only; a restart clears them.
- Unsent messages stay in the context, marked as unsent.
- With Anthropic, the bot also looks at up to `context_max_images` photos per reply: a
  quoted one first, then the newest. They are downloaded only when the bot is called,
  shrunk to `context_image_size`, and kept in memory with their message.
- Photos are numbered per chat (`[圖片1]`, `[圖片2]`...), in album order. A photo keeps its
  number in later prompts, and those not sent this time are marked so.
- Stickers and other files are only noted as `[貼圖]`, `[檔案]` and so on.

## Joining In

In groups, the bot sometimes joins in without being called. `interject_chance` in
`config.yaml` sets how often (0 turns it off), and `interject_cooldown_minutes` the
time between two. The LLM stays quiet if the topic is serious or it has nothing to add.

## Stickers

The bot can add a sticker to a reply, chosen by mood from `stickers` in `config.yaml`.
The LLM also scores how well a sticker suits the reply: one is sent if the score reaches
`sticker_min_score`, with a probability of `sticker_chance`.
It is part of the same reply, so it doesn't count towards LINE's message quota.
Only stickers in [LINE's list](https://developers.line.biz/en/docs/messaging-api/sticker-list/)
can be sent by bots.

## Tests

```bash
python -m unittest discover -s tests
```

## License

MIT

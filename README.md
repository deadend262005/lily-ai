# Lily AI Assistant

Lily is a local-first terminal assistant that sends bounded conversation context to an
Ollama model on your machine. Optional voice input uses Faster-Whisper and optional
spoken replies use Kokoro ONNX. Conversation history and user-managed memories are kept
in a local SQLite database.

Lily does not require paid API tokens by default. Local inference still uses system RAM,
GPU memory when configured, and compute; performance depends on the selected model and
hardware.

## Project overview

Lily has a single Python entry point (`lily.py`) with clearly separated classes for
Ollama requests, SQLite history and memory, audio capture, transcription, speech
synthesis, and CLI orchestration. The default installation uses only the Python
standard library. Voice libraries and their native system requirements are optional.

### Architecture

```mermaid
flowchart LR
    U[Terminal user] --> CLI[CLI and session logic]
    MIC[Opt-in microphone] --> VAD[WebRTC VAD]
    VAD --> STT[Faster-Whisper]
    STT --> CLI
    CLI --> CTX[Bound recent context]
    MEM[SQLite memories] --> CTX
    HIST[SQLite conversation history] --> CLI
    CTX --> O[Ollama local HTTP API]
    O --> CLI
    CLI --> TTS[Kokoro ONNX]
    TTS --> SPK[Audio output]
    CLI --> U
```

### Request flow

- **Text:** Lily recognizes CLI commands, bounds the recent chat context, adds a small
  number of relevant saved memories when enabled, calls Ollama, and stores the user and
  assistant messages in SQLite.
- **Voice:** Push-to-talk (`/voice`), continuous listening (`/listen`), and wake
  monitoring (`/wake on`) start only when explicitly requested. Audio is captured and
  processed locally in memory. Recognized text follows the same chat and storage path.
  Kokoro speech output is optional and can be disabled with `--no-speech` or `/speech off`.

## Technology

Python 3.12, Ollama, SQLite, Faster-Whisper, WebRTC VAD, SoundDevice, Kokoro ONNX,
pytest, Docker Compose, and GitHub Actions.

## Install on Fedora or Linux

Install Python 3.12 and audio build/runtime support (audio packages are only needed for
voice mode):

```bash
sudo dnf install python3.12 python3.12-pip espeak-ng portaudio
cd ~/lily-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install voice support separately when wanted:

```bash
python -m pip install -e '.[voice]'
```

On distributions other than Fedora, install the equivalent PortAudio and eSpeak NG
system packages. SoundDevice may need access to the selected audio device.

## Ollama and local model

Install Ollama using its official instructions, start its service, and download the
model separately from Lily:

```bash
ollama pull qwen2.5:7b
ollama list
```

Lily defaults to `qwen2.5:7b` and `http://localhost:11434/api/chat`. Another model can
be selected with `--model` or `LILY_MODEL`. Model files are managed by Ollama; they are
not included in this repository or the Lily container image.

## Run Lily locally

```bash
source .venv/bin/activate
python -m lily --no-speech
```

For speech output, install the Kokoro voice extra and download both assets explicitly:

```bash
mkdir -p models
curl --fail --location --output models/kokoro-v1.0.onnx \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl --fail --location --output models/voices-v1.0.bin \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin
python -m lily
```

Voice input additionally needs Faster-Whisper and microphone permissions. The first
Faster-Whisper use may download its speech recognition model. The optional wake-word
filter requires a separately supplied compatible ONNX model; Lily does not ship one.

### CLI commands

| Command | Behavior |
| --- | --- |
| `/help` | Show available commands |
| `/history` | Show the current session's conversation |
| `/reset` | Clear the current session's context and message rows |
| `/voice [seconds]` | Record one push-to-talk utterance |
| `/listen` | Start continuous voice interaction |
| `/wake on\|off` | Start or stop opt-in wake phrase monitoring |
| `/stop` | Stop an active continuous voice mode |
| `/speech on\|off` | Enable or disable spoken replies |
| `/voices` | List Kokoro voices |
| `/remember <fact>` | Save a fact after explicit request |
| `/memories` | List saved facts |
| `/forget <id>` / `/forget all` | Remove saved fact(s), with confirmation for all |
| `/memory on\|off` | Enable or disable memory retrieval and saving |
| `/quit` | Exit and close the database |

See `/help` for the complete runtime command list. CLI conversation history is grouped
by session; `/history` shows the current session. `/reset` deletes that session's rows
from SQLite as well as clearing active model context. Long-term memories are stored
separately and persist across sessions; `/forget` manages them. Lily creates SQLite
database files with owner-only permissions on POSIX systems.

## Configuration

All options can be supplied through CLI flags. The core model settings also accept these
environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LILY_MODEL` | `qwen2.5:7b` | Installed Ollama model |
| `LILY_OLLAMA_URL` | `http://localhost:11434/api/chat` | Ollama chat endpoint |
| `LILY_OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `LILY_TEMPERATURE` | `0.7` | Generation temperature, 0–2 |
| `LILY_MAX_OUTPUT_TOKENS` | `512` | Maximum response tokens |
| `LILY_CONTEXT_MESSAGES` | `16` | Maximum recent chat messages sent |
| `LILY_CONTEXT_CHARACTERS` | `12000` | Character budget for recent chat |
| `LILY_DATABASE` | `lily_history.db` | SQLite database path |
| `LILY_LOG_LEVEL` | `WARNING` | Python logging level |
| `LILY_TTS_VOICE` | `af_heart` | Kokoro voice name |
| `LILY_TTS_MODEL` | `models/kokoro-v1.0.onnx` | Kokoro model path |
| `LILY_TTS_VOICES` | `models/voices-v1.0.bin` | Kokoro voice pack path |
| `LILY_WAKE_MODEL` | unset | Optional wake phrase ONNX model |

For example:

```bash
python -m lily --model llama3.1:8b --temperature 0.4 \
  --max-output-tokens 400 --context-messages 12 --no-speech
```

Lily includes at most the configured recent-message and character limits in an Ollama
request; older messages are not resent on every turn. SQLite history remains available
for the session history command. Generation settings are sent as Ollama request options.

## Docker

The container is intended for text interaction. It uses Python 3.12, runs as an
unprivileged user, stores the SQLite database in a named volume, and connects to Ollama
through Compose. It does not include model weights.

```bash
cp .env.example .env
docker compose build
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5:7b
docker compose run --rm lily
```

`docker compose run` attaches an interactive Lily CLI. To stop background services, run
`docker compose down`; named volumes remain unless explicitly removed. The persistent
SQLite volume is `lily_data`, and Ollama's downloaded models are in `ollama_models`.
The Compose health check requires Ollama's local API to respond before starting Lily.

GPU access is host-specific. Configure GPU passthrough for the Ollama service using the
appropriate NVIDIA Container Toolkit or other runtime instructions for your OS and
Docker version. The default Compose file does not claim or configure GPU access.

**Audio limitations:** A standard container does not automatically have access to the
host microphone, speakers, PulseAudio/PipeWire socket, or device permissions. Audio
packages and host audio-device wiring are not configured in this image; voice features
are not supported by the documented container run command. Use the local Linux install
for voice, or separately configure and secure the host's audio device and socket mounts.

## Tests and development

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

Tests mock Ollama responses and audio/model interfaces. They do not establish that a
physical microphone, speaker, model download, Ollama server, or GPU works on a given
machine. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance.

## Privacy and security

- Ollama inference and SQLite storage are local by default. Selecting a remote Ollama
  URL sends prompts to that server; only use endpoints you trust.
- Microphone use is opt-in. Captured audio buffers are processed in memory and are not
  written to files by the current implementation.
- Conversation text and saved memories can contain sensitive data. Keep the SQLite file
  private and do not attach it to bug reports. `/reset` does not delete stored rows.
- The memory feature is explicit and separate from chat history. Lily rejects secret-like
  memory values and redacts detected secret-like chat content, but this is heuristic and
  does not replace careful handling of private data.
- `.env`, databases, voice recordings, and model assets are excluded by `.gitignore`.
  Review `git status` before committing.

## Current limitations

- Voice support depends on host audio devices, native libraries, and local speech models.
- Wake phrase detection uses local speech recognition; a custom wake model is optional
  and not bundled. Lily does not verify speaker identity.
- Conversation topic and memory retrieval rely on lightweight lexical heuristics.
- Lily has no external action tools; it cannot send messages, browse, or control other
  applications.
- Docker is documented for text mode only. Audio passthrough and GPU access require
  separate host-specific setup.

## Roadmap

- Split the mature single-module implementation into smaller tested modules while
  preserving the `python -m lily` and `import lily` interfaces.
- Add broader configuration-loading and input-validation coverage.
- Improve platform-specific packaging guidance for local audio support.
- Evaluate context and memory retrieval behavior with a documented, privacy-safe test set.

## License

Lily is distributed under the MIT License. See [LICENSE](LICENSE) for the full terms.

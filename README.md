# 🎙️ Async Voice Assistant (Python)

A fully asynchronous, local-first **AI Voice Assistant** built with Python.  
It supports **speech-to-text (STT)**, **retrieval-augmented generation (RAG)**, **streaming LLM responses**, and **text-to-speech (TTS)** with sentence-level playback.

This project is designed with **clean architecture**, **async safety**, and **modular components**, making it easy to extend with memory, barge-in, and custom skills.

---

## ✨ Features

- 🎧 **Speech-to-Text (STT)** using `faster-whisper`
- 🧠 **LLM Brain** with OpenAI (streaming responses)
- 📚 **RAG (Retrieval-Augmented Generation)** using ChromaDB
- 🔊 **Text-to-Speech (TTS)** using OpenAI TTS (`gpt-4o-mini-tts`, voice `shimmer`)
- ⚡ **Fully Async Architecture**
- 🧩 Clean separation of Listener / Speaker / Engine
- 🗂️ Local vector database for contextual grounding
- 🌐 **Web UI** via FastAPI + WebSockets (`server.py` & `static/index.html`)
- 🔁 Continuous listening loop with energy-based VAD
- 🛑 Graceful shutdown with `Ctrl + C`

---

## 🏗️ Project Structure

```text
.
├── main.py              # CLI voice assistant entry point
├── server.py            # FastAPI + WebSocket server for the web UI
├── ingest.py            # PDF/TXT ingestion script into ChromaDB
├── requirements.txt     # Python dependencies
├── data/                # Knowledge base documents (.pdf, .txt)
├── database/chroma_db/  # Persisted Chroma vector store
├── static/
│   └── index.html       # Web UI client
└── src/
    ├── audio/
    │   ├── listener.py  # AsyncRecorder (sounddevice + faster-whisper)
    │   └── speaker.py   # AsyncPlayer (non-blocking audio playback)
    ├── brain/
    │   └── engine.py    # AssistantEngine (ChromaDB RAG + OpenAI streaming)
    └── utils/
        └── helpers.py   # Environment loading and directory setup
```

---

## 🧱 System Architecture

```mermaid
flowchart TD
    Mic[🎤 Microphone] --> Listener[AsyncRecorder<br/>Whisper STT]

    Listener -->|Text| MainLoop[Main Event Loop<br/>asyncio]

    MainLoop -->|User Query| Engine[AssistantEngine]

    Engine -->|Similarity Search| VectorDB[(ChromaDB)]
    VectorDB -->|Context| Engine

    Engine -->|Token Stream| MainLoop

    MainLoop -->|Sentence Buffer| TTS[OpenAI TTS<br/>gpt-4o-mini-tts]

    TTS -->|Audio File| Speaker[AsyncPlayer]

    Speaker -->|Playback| Output[🔊 Speaker]

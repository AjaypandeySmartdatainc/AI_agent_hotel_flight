# Interactive Intent-Disambiguation Booking Agent (LangGraph + Gemini)

A stateful multi-turn conversational agent built with **LangGraph** and **Google Gemini** (`langchain-google-genai`). It resolves ambiguous requests (e.g., *"Book me a room"* → Hotel Room vs. Clinical Appointment vs. Meeting Room), collects required domain slots, supports mid-conversation intent switching, and confirms before executing bookings using LangGraph `interrupt()` and `Command(resume=...)`.

## Setup

1. Create and activate the virtual environment:
   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install -e ".[dev]"
   ```

2. Configure your Gemini API key:
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY=... inside .env
   ```

3. Run the **Flask Web UI**:
   ```bash
   .venv/bin/python -m web.app
   ```
   Then open `http://127.0.0.1:5000` in your browser.

4. Or run the **interactive CLI**:
   ```bash
   .venv/bin/python -m cli
   ```

5. Run the automated test suite (uses deterministic scripted analyzers, no API key needed):
   ```bash
   .venv/bin/pytest -v
   ```

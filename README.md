# Interactive Booking & Utility AI Assistant (LangGraph + Gemini)

A stateful, multi-turn conversational AI assistant built with **LangGraph**, **Google Gemini** (`langchain-google-genai`), **Pydantic v2**, and **Flask**.

It resolves ambiguous requests (for example, *"Book me a room"* → **Hotel Room** vs. **Clinical Appointment**), collects and validates required domain slots, supports mid-conversation intent switching, runs availability/weather tools, presents interactive tap-tap controls and option cards, and confirms with the user before executing bookings using LangGraph `interrupt()` and `Command(resume=...)`.

---

## Table of Contents

- [Key Features](#key-features)
- [Supported Domains & Intents](#supported-domains--intents)
- [Architecture & LangGraph Workflow](#architecture--langgraph-workflow)
- [Tools & External Integrations](#tools--external-integrations)
- [Web UI & REST API](#web-ui--rest-api)
- [Interactive CLI](#interactive-cli)
- [Project Structure](#project-structure)
- [Setup & Configuration](#setup--configuration)
- [Running the Assistant](#running-the-assistant)
- [Testing](#testing)

---

## Key Features

- **Intent Disambiguation**: Automatically detects underspecified requests (such as *"book me a room"*) or low-confidence classifications (below `0.70` confidence) and asks the user to clarify from candidate domains (up to `3` clarification attempts before graceful fallback).
- **Multi-Domain Slot Filling & Validation**: Uses Pydantic v2 models in `DOMAIN_REGISTRY` to validate extracted slots, coerce natural numeric strings (e.g., `"2 guests"` → `2`, `"60 minutes"` → `60`), enforce constraints (e.g., `check_out_date` must be after `check_in_date`), and re-prompt with specific error notes on invalid values (up to `6` slot attempts).
- **Mid-Conversation Intent Switching**: If a user changes their mind mid-flow (e.g., switching from a hotel booking to a flight), compatible slots are preserved while incompatible slots and prior search results are cleared.
- **Human-in-the-Loop Interrupts**: Pauses graph execution cleanly at greetings, disambiguation, slot prompts, hotel selection, and final booking confirmation via LangGraph `interrupt()`, resuming seamlessly with `Command(resume=...)` across both Web and CLI clients.
- **Confirmation with Edit & Cancel Support**: Before finalizing a booking, the assistant summarizes all collected details and availability notes. Users can **confirm**, **request edits** (returning to intent/slot processing), or **cancel** at any point.
- **Interactive Tap-Tap Controls & Option Cards**: In the Flask Web UI, missing flight and hotel preferences are surfaced as clickable date/chip selectors, and search results are rendered as interactive flight and hotel cards with external booking links.
- **Live State Inspector & SQLite Persistence**: All user profiles/preferences, conversation checkpoints, chat messages, search/weather history, and confirmed bookings are persisted in SQLite (`data/booking_agent.db` by default, configurable via `BOOKING_DB_PATH`). The Web UI includes a side panel showing real-time LangGraph state plus saved bookings and recent conversations across reloads.
- **Deterministic Tool-Call Guard**: Wraps Gemini tool-bound calls with `_select_valid_tool_response` so that if the model fails to emit the exact expected domain tool call, a deterministic `AIMessage` tool call is constructed from the validated slots.

---

## Supported Domains & Intents

The assistant classifies every turn into one of nine `IntentType` values (`src/agent/state.py`):

### Active Domains (`DOMAIN_REGISTRY` in `src/agent/schemas.py`)

| Intent | Display Name | Required Slots | Optional Slots | Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `hotel_booking` | **Hotel Room** | `location`, `check_in_date`, `check_out_date`, `guests` (`1–20`), `preference` (`Low Price`, `Popular`, `Mid-Range`, `High Price`) | `room_type` (default `standard`), `selected_hotel` | Searches hotels, prompts user to select a hotel card (`select_option`), confirms, and generates a `HTL-XXXXXXXX` reservation. |
| `clinical_appointment` | **Clinical Appointment** | `specialty_or_doctor`, `preferred_date`, `patient_name` | `time_preference` (default `any available`), `reason` (disease/symptoms), `clinic_location` | Searches doctors, hospitals, and disease guidance with clickable links, confirms details, and generates a `CLN-XXXXXXXX` reservation. |
| `flight_booking` | **Flight Booking** | `origin`, `destination`, `departure_date`, `cabin_class` (`Economy`, `Premium Economy`, `Business`, `First`), `preference` (`Cheapest`, `Popular`, `Fastest`, `Direct`), `passengers` (`1–9`) | `selected_flight` | Searches flights via web/provider links and returns ranked flight cards with direct booking links (`finalize_flight_search`). |
| `weather` | **Weather Check** | `location` | `date` | Fetches live current conditions and daily forecast from Open-Meteo (`finalize_weather`). |

### Conversational & Control Intents

- `greeting`: Responds with a friendly welcome listing supported capabilities and pauses for the user's actual request.
- `cancel`: Immediately cancels the active request (`cancel_booking`).
- `ambiguous`: Triggers `clarify_intent` with candidate domain options.
- `out_of_scope`: Politely explains the assistant's supported domains (`fallback_response`).

---

## Architecture & LangGraph Workflow

The conversation graph is assembled in `build_graph()` (`src/agent/graph.py`) using `StateGraph(AgentState)` and a custom `SqliteCheckpointSaver` (`src/agent/db.py`) backed by `BookingDatabase` (or any custom `BaseCheckpointSaver`).

```mermaid
flowchart TD
    START([START]) --> understand_intent[understand_intent]

    understand_intent -->|greeting| greet_user[greet_user interrupt]
    greet_user --> understand_intent

    understand_intent -->|ambiguous / low confidence| clarify_intent[clarify_intent interrupt]
    clarify_intent --> understand_intent

    understand_intent -->|cancel| cancel_booking[cancel_booking]
    understand_intent -->|out_of_scope / max retries| fallback_response[fallback_response]
    understand_intent -->|clear domain intent| extract_and_validate_slots[extract_and_validate_slots]

    extract_and_validate_slots -->|missing / invalid slots| ask_for_slots[ask_for_slots interrupt]
    ask_for_slots --> understand_intent
    extract_and_validate_slots -->|max slot attempts| fallback_response

    extract_and_validate_slots -->|weather| prepare_utility_call[prepare_utility_call]
    prepare_utility_call --> utility_tools[ToolNode: utility_tools]
    utility_tools --> finalize_weather[finalize_weather]
    finalize_weather --> END([END])

    extract_and_validate_slots -->|booking domain| prepare_availability_check[prepare_availability_check]
    prepare_availability_check --> availability_tools[ToolNode: availability_tools]
    availability_tools --> process_availability[process_availability]

    process_availability -->|flight_booking| finalize_flight_search[finalize_flight_search]
    finalize_flight_search --> END

    process_availability -->|hotel_booking needs selection| select_option[select_option interrupt]
    select_option --> confirm_booking[confirm_booking interrupt]
    process_availability -->|clinical / hotel selected| confirm_booking

    confirm_booking --> parse_confirmation[parse_confirmation]
    parse_confirmation -->|confirm| prepare_booking_call[prepare_booking_call]
    parse_confirmation -->|edit| understand_intent
    parse_confirmation -->|cancel| cancel_booking

    prepare_booking_call --> booking_tools[ToolNode: booking_tools]
    booking_tools --> finalize_booking[finalize_booking]
    finalize_booking --> END

    cancel_booking --> END
    fallback_response --> END
```

### Shared Graph State (`AgentState`)

Persisted per `thread_id` across turns:
- `messages`: Annotated message history (`add_messages` reducer); `ToolMessage` and empty tool-call `AIMessage` entries are filtered before non-tool Gemini calls via `filter_conversational_messages()`.
- `intent`, `intent_confidence`, `candidate_intents`: Current domain classification and ambiguity candidates.
- `slots`, `missing_slots`, `slot_errors`: Collected/validated parameters and validation feedback.
- `clarification_attempts`, `slot_attempts`: Loop guards (`MAX_CLARIFICATION_ATTEMPTS = 3`, `MAX_SLOT_ATTEMPTS = 6`).
- `availability_info`, `flight_options`, `hotel_options`: Results from availability/search tools.
- `tools_used`: Ordered list of executed LangChain tool names.
- `confirmation_reply`, `booking_status`, `booking_result`, `final_response`: Confirmation tracking and final output (`collecting`, `selecting_flight`, `selecting_hotel`, `awaiting_confirmation`, `confirmed`, `cancelled`, `completed`).

---

## Tools & External Integrations

Defined in `src/agent/tools.py` and backed by `src/agent/services.py`:

- **Availability & Search Tools (`AVAILABILITY_TOOLS`)**:
  - `check_hotel_availability`: Queries DuckDuckGo HTML (`_search_duckduckgo`) for web sources and returns ranked hotel tiers (`HTL-BUDGET`, `HTL-POPULAR`, `HTL-LUXURY`) with calculated nights, total pricing, amenities, and booking URLs (falls back to Google Travel Hotels URLs if offline/rate-limited).
  - `find_clinical_slots`: Searches doctors, hospitals, and disease guidance, returning ranked options and reference links.
  - `search_flights_tool`: Queries DuckDuckGo HTML for route sources and returns ranked flight options (`6E-204`, `AI-806`, `UK-951`) scaled by `cabin_class` and `passengers`, sorted by `Cheapest`, `Popular`, `Fastest`, or `Direct` (falls back to route-specific provider URLs if offline).
- **Booking Tools (`BOOKING_TOOLS`)**:
  - `book_hotel_room_tool` → `HTL-XXXXXXXX`
  - `book_clinical_appointment_tool` → `CLN-XXXXXXXX`
  - `book_flight_tool` → `FLT-XXXXXXXX`
- **Utility Tools (`UTILITY_TOOLS`)**:
  - `get_weather_tool`: Calls the **Open-Meteo Geocoding API** (`geocoding-api.open-meteo.com`) and **Open-Meteo Forecast API** (`api.open-meteo.com`) to return current temperature, apparent temperature, humidity, wind speed, WMO weather condition, daily high/low, and precipitation probability, with graceful error fallback.

---

## Web UI & REST API

Implemented in `src/web/app.py`, `src/web/templates/index.html`, `src/web/static/app.js`, and `src/web/static/style.css`.

### Endpoints

- `GET /` — Serves the interactive chat UI and live LangGraph state inspector.
- `GET /api/health` — Returns `{"status": "ok"}`.
- `POST /api/reset` — Generates and returns a fresh `{"thread_id": "web-..."}`.
- `POST /api/chat` — Accepts `{"message": "...", "thread_id": "...", "user_id": "..."}` (auto-generates `thread_id` if omitted, or starts a fresh thread if the previous thread already reached `END`). Returns:
  - `thread_id`, `user_id`, `reply`, `interrupt_type`
  - `options` (quick-reply chips for disambiguation or confirmation)
  - `tap_controls` (interactive date/chip selectors for flights and hotels)
  - `flights`, `hotels`, `clinical_options`, `web_sources`
  - `intent`, `intent_display`, `slots`, `missing_slots`, `tools_used`, `booking_status`, `booking_result`
- `GET /api/bookings` & `GET /api/bookings/<confirmation_id>` — List or fetch confirmed bookings stored in SQLite.
- `GET /api/threads`, `GET /api/threads/<thread_id>`, & `DELETE /api/threads/<thread_id>` — List, restore (messages + checkpoints + pending interrupts), or delete conversation threads.
- `GET /api/users/<user_id>` & `PUT /api/users/<user_id>` — Retrieve or update stored user profiles and learned preferences.
- `GET /api/history` — List flight/hotel/clinical search and weather lookup history stored in SQLite.

---

## Interactive CLI

`src/cli.py` provides a terminal chat loop using `build_graph()`, `get_pending_interrupt()`, and `Command(resume=...)`. Type `quit` or `exit` (or press `Ctrl+C`) to end the session.

---

## Project Structure

```text
.
├── .env.example              # Sample environment configuration
├── pyproject.toml            # Package metadata, dependencies, and pytest config
├── README.md                 # Project documentation
├── src/
│   ├── cli.py                # Interactive terminal runner
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── db.py             # SQLite BookingDatabase store & SqliteCheckpointSaver
│   │   ├── graph.py          # StateGraph assembly, make_initial_state, get_pending_interrupt
│   │   ├── llm.py            # IntentAnalyzer protocol, GeminiAnalyzer, tool-call helpers
│   │   ├── nodes.py          # Graph nodes, tap-control builder, and conditional routers
│   │   ├── prompts.py        # System prompts for intent/slot extraction and confirmation
│   │   ├── schemas.py        # Pydantic slot models, IntentAnalysis, DOMAIN_REGISTRY
│   │   ├── services.py       # Booking handlers, DuckDuckGo search, Open-Meteo weather
│   │   └── state.py          # AgentState TypedDict, IntentType, BookingStatus
│   └── web/
│       ├── __init__.py
│       ├── app.py            # Flask app factory (create_app) and REST API
│       ├── static/
│       │   ├── app.js        # Chat UI, tap-tap controls, cards, and state inspector
│       │   └── style.css     # UI styling
│       └── templates/
│           └── index.html    # Web UI layout
└── tests/
    ├── test_booking_agent.py # Graph, disambiguation, validation, switching, weather & flight tests
    └── test_flask_app.py     # Flask API, UI routes, greeting, and tap-tap flow tests
```

---

## Setup & Configuration

### Prerequisites

- Python `>=3.11`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A Google Gemini API key

### Installation

1. Create and activate the virtual environment, then install the package with dev dependencies:
   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install -e ".[dev]"
   ```

2. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set your API key and optional overrides:
   ```env
   # Supports either GEMINI_API_KEY or GOOGLE_API_KEY
   GEMINI_API_KEY=your_gemini_api_key_here

   # Optional: override default Gemini model (default: gemini-2.5-flash)
   GEMINI_MODEL=gemini-2.5-flash

   # Optional: SQLite database path (default: data/booking_agent.db)
   BOOKING_DB_PATH=data/booking_agent.db
   ```
   When running the Flask app, `PORT` can also be set in the environment (defaults to `5000`).

---

## Running the Assistant

### Flask Web UI

```bash
.venv/bin/python -m web.app
```

Then open `http://127.0.0.1:5000` in your browser.

### Interactive CLI

```bash
.venv/bin/python -m cli
```

---

## Testing

Run the automated test suite with `pytest`:

```bash
.venv/bin/pytest -v
```

All **28 tests** across `tests/test_booking_agent.py` (20 tests), `tests/test_flask_app.py` (5 tests), and `tests/test_sqlite_persistence.py` (3 tests) use deterministic scripted `IntentAnalyzer` implementations, isolated temporary SQLite databases, and mocked/offline-safe tool paths, so **no Gemini API key is required** to run the test suite.

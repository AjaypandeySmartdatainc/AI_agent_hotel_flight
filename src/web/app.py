"""Flask application exposing the interactive LangGraph booking & weather UI and SQLite-backed API."""

import os
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from flask import Flask, jsonify, render_template, request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from agent.db import BookingDatabase, SqliteCheckpointSaver, get_database, use_database
from agent.graph import build_graph, get_pending_interrupt, make_initial_state
from agent.llm import IntentAnalyzer
from agent.schemas import DOMAIN_REGISTRY


def _build_ui_options(interrupt_payload: dict[str, Any]) -> list[dict[str, str]]:
    """Build clickable quick-reply chips for disambiguation or confirmation interrupts."""
    interrupt_type = interrupt_payload.get("type")
    if interrupt_type == "intent_clarification":
        return [
            {"label": opt["label"], "value": f"I want to book a {opt['label'].lower()}"}
            for opt in interrupt_payload.get("options", [])
            if isinstance(opt, dict) and "label" in opt
        ]
    if interrupt_type == "confirmation":
        return [
            {"label": "Confirm Booking", "value": "confirm"},
            {"label": "Cancel", "value": "cancel"},
        ]
    return []


def create_app(
    analyzer: IntentAnalyzer | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    db: BookingDatabase | None = None,
    db_path: str | Path | None = None,
) -> Flask:
    """Create and configure the Flask application with SQLite persistence."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    if db is not None:
        active_db = db
    elif isinstance(checkpointer, SqliteCheckpointSaver):
        active_db = checkpointer.db
    else:
        active_db = get_database(db_path)

    active_checkpointer = checkpointer or SqliteCheckpointSaver(db=active_db)

    graph_lock = threading.Lock()
    state_holder: dict[str, Any] = {
        "graph": build_graph(
            analyzer=analyzer,
            checkpointer=active_checkpointer,
            db=active_db,
        )
        if analyzer is not None
        else None
    }

    def _get_graph():
        if state_holder["graph"] is None:
            with graph_lock:
                if state_holder["graph"] is None:
                    state_holder["graph"] = build_graph(
                        checkpointer=active_checkpointer,
                        db=active_db,
                    )
        return state_holder["graph"]

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/api/reset")
    def reset():
        payload = request.get_json(silent=True) or {}
        user_id = (payload.get("user_id") or "").strip() or "default"
        thread_id = f"web-{uuid4().hex[:8]}"
        active_db.upsert_thread(thread_id, user_id=user_id, booking_status="ready")
        return jsonify({"thread_id": thread_id, "user_id": user_id})

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        message = (payload.get("message") or "").strip()
        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400

        try:
            graph = _get_graph()
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 503

        user_id = (payload.get("user_id") or "").strip() or "default"
        thread_id = (payload.get("thread_id") or "").strip() or f"web-{uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

        try:
            with use_database(active_db):
                pending = get_pending_interrupt(graph, config)
                if pending is not None:
                    active_db.add_message(thread_id, "user", message, user_id=user_id)
                    result = graph.invoke(Command(resume=message), config)
                else:
                    snapshot = graph.get_state(config)
                    if snapshot.values and not snapshot.next:
                        thread_id = f"web-{uuid4().hex[:8]}"
                        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
                    active_db.add_message(thread_id, "user", message, user_id=user_id)
                    result = graph.invoke(make_initial_state(message), config)
        except Exception as exc:  # pragma: no cover - runtime LLM/API safeguard
            return jsonify({"error": f"Agent execution error: {exc}"}), 500

        next_interrupt = get_pending_interrupt(graph, config)
        state_values = graph.get_state(config).values or result

        tap_controls: list[dict[str, Any]] = []
        flights: list[dict[str, Any]] = []
        hotels: list[dict[str, Any]] = []
        clinical_options: list[dict[str, Any]] = []
        web_sources: list[dict[str, str]] = []

        intent = state_values.get("intent")
        booking_status = state_values.get("booking_status")

        if next_interrupt is not None:
            reply_text = next_interrupt.get("question") or str(next_interrupt)
            interrupt_type = next_interrupt.get("type")
            options = _build_ui_options(next_interrupt)
            tap_controls = next_interrupt.get("tap_controls") or []
            flights = next_interrupt.get("flights") or []
            hotels = next_interrupt.get("hotels") or []
            clinical_options = next_interrupt.get("clinical_options") or []
            web_sources = next_interrupt.get("web_sources") or []
        else:
            reply_text = state_values.get("final_response") or "Done."
            interrupt_type = None
            options = []
            if intent == "flight_booking" and booking_status == "completed":
                flights = state_values.get("flight_options") or []
                web_sources = (state_values.get("availability_info") or {}).get("web_sources") or []
            elif intent == "clinical_appointment" and booking_status == "completed":
                avail = state_values.get("availability_info") or {}
                clinical_options = avail.get("clinical_options") or []
                web_sources = avail.get("web_sources") or []

        active_db.upsert_thread(
            thread_id,
            user_id=user_id,
            intent=intent,
            booking_status=booking_status,
            slots=state_values.get("slots") or {},
            missing_slots=state_values.get("missing_slots") or [],
            tools_used=state_values.get("tools_used") or [],
            final_response=None if next_interrupt is not None else reply_text,
        )
        active_db.add_message(
            thread_id,
            "assistant",
            reply_text,
            user_id=user_id,
            metadata={
                "interrupt_type": interrupt_type,
                "intent": intent,
                "booking_status": booking_status,
                "options": options,
                "tap_controls": tap_controls,
                "flights": flights,
                "hotels": hotels,
                "clinical_options": clinical_options,
                "web_sources": web_sources,
            },
        )

        spec = DOMAIN_REGISTRY.get(intent) if intent else None

        return jsonify(
            {
                "thread_id": thread_id,
                "user_id": user_id,
                "reply": reply_text,
                "interrupt_type": interrupt_type,
                "options": options,
                "tap_controls": tap_controls,
                "flights": flights,
                "hotels": hotels,
                "clinical_options": clinical_options,
                "web_sources": web_sources,
                "intent": intent,
                "intent_display": spec.display_name if spec else None,
                "slots": state_values.get("slots") or {},
                "missing_slots": state_values.get("missing_slots") or [],
                "tools_used": state_values.get("tools_used") or [],
                "booking_status": booking_status,
                "booking_result": state_values.get("booking_result"),
            }
        )

    @app.get("/api/bookings")
    def list_bookings():
        user_id = (request.args.get("user_id") or "").strip() or None
        thread_id = (request.args.get("thread_id") or "").strip() or None
        limit = min(max(request.args.get("limit", default=50, type=int), 1), 200)
        return jsonify(
            {
                "bookings": active_db.list_bookings(
                    user_id=user_id,
                    thread_id=thread_id,
                    limit=limit,
                )
            }
        )

    @app.get("/api/bookings/<confirmation_id>")
    def get_booking(confirmation_id: str):
        booking = active_db.get_booking(confirmation_id)
        if booking is None:
            return jsonify({"error": "Booking not found."}), 404
        return jsonify(booking)

    @app.get("/api/threads")
    def list_threads():
        user_id = (request.args.get("user_id") or "").strip() or None
        limit = min(max(request.args.get("limit", default=50, type=int), 1), 200)
        return jsonify({"threads": active_db.list_threads(user_id=user_id, limit=limit)})

    @app.get("/api/threads/<thread_id>")
    def get_thread(thread_id: str):
        thread = active_db.get_thread(thread_id)
        if thread is None:
            return jsonify({"error": "Thread not found."}), 404

        pending = None
        if state_holder["graph"] is not None:
            pending = get_pending_interrupt(
                state_holder["graph"],
                {"configurable": {"thread_id": thread_id, "user_id": thread["user_id"]}},
            )
        else:
            # Check checkpoint directly via checkpointer if graph not lazily instantiated yet
            tup = active_checkpointer.get_tuple({"configurable": {"thread_id": thread_id}})
            if tup and tup.pending_writes:
                for _, ch, val in tup.pending_writes:
                    if ch == "__interrupt__" and val:
                        first = val[0]
                        val_obj = getattr(first, "value", first)
                        pending = val_obj if isinstance(val_obj, dict) else {"question": str(val_obj)}
                        break

        intent = thread.get("intent")
        spec = DOMAIN_REGISTRY.get(intent) if intent else None
        return jsonify(
            {
                "thread": {
                    **thread,
                    "intent_display": spec.display_name if spec else None,
                },
                "messages": active_db.get_messages(thread_id),
                "bookings": active_db.list_bookings(thread_id=thread_id),
                "pending_interrupt": pending,
                "options": _build_ui_options(pending) if pending else [],
            }
        )

    @app.delete("/api/threads/<thread_id>")
    def delete_thread(thread_id: str):
        active_db.delete_thread_records(thread_id)
        active_checkpointer.delete_thread(thread_id)
        return jsonify({"deleted": True, "thread_id": thread_id})

    @app.get("/api/users/<user_id>")
    def get_user(user_id: str):
        user = active_db.get_user(user_id)
        if user is None:
            return jsonify({"error": "User not found."}), 404
        return jsonify(user)

    @app.put("/api/users/<user_id>")
    def upsert_user(user_id: str):
        payload = request.get_json(silent=True) or {}
        user = active_db.upsert_user(
            user_id,
            name=payload.get("name"),
            email=payload.get("email"),
            phone=payload.get("phone"),
            preferred_location=payload.get("preferred_location"),
            preferred_cabin_class=payload.get("preferred_cabin_class"),
            preferred_hotel_tier=payload.get("preferred_hotel_tier"),
            metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
        )
        return jsonify(user)

    @app.get("/api/history")
    def list_history():
        user_id = (request.args.get("user_id") or "").strip() or None
        thread_id = (request.args.get("thread_id") or "").strip() or None
        domain = (request.args.get("domain") or "").strip() or None
        limit = min(max(request.args.get("limit", default=50, type=int), 1), 200)
        return jsonify(
            {
                "history": active_db.list_search_history(
                    user_id=user_id,
                    thread_id=thread_id,
                    domain=domain,
                    limit=limit,
                )
            }
        )

    return app


def main() -> None:
    app = create_app()
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug)


if __name__ == "__main__":
    main()

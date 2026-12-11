"""Flask application exposing the interactive LangGraph booking & weather UI and API."""

import os
import threading
from typing import Any
from uuid import uuid4

from flask import Flask, jsonify, render_template, request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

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
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    graph_lock = threading.Lock()
    state_holder: dict[str, Any] = {
        "graph": build_graph(analyzer=analyzer, checkpointer=checkpointer)
        if analyzer is not None
        else None
    }

    def _get_graph():
        if state_holder["graph"] is None:
            with graph_lock:
                if state_holder["graph"] is None:
                    state_holder["graph"] = build_graph(checkpointer=checkpointer)
        return state_holder["graph"]

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/api/reset")
    def reset():
        return jsonify({"thread_id": f"web-{uuid4().hex[:8]}"})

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

        thread_id = (payload.get("thread_id") or "").strip() or f"web-{uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}

        try:
            pending = get_pending_interrupt(graph, config)
            if pending is not None:
                result = graph.invoke(Command(resume=message), config)
            else:
                snapshot = graph.get_state(config)
                if snapshot.values and not snapshot.next:
                    thread_id = f"web-{uuid4().hex[:8]}"
                    config = {"configurable": {"thread_id": thread_id}}
                result = graph.invoke(make_initial_state(message), config)
        except Exception as exc:  # pragma: no cover - runtime LLM/API safeguard
            return jsonify({"error": f"Agent execution error: {exc}"}), 500

        next_interrupt = get_pending_interrupt(graph, config)
        state_values = graph.get_state(config).values or result

        tap_controls: list[dict[str, Any]] = []
        flights: list[dict[str, Any]] = []
        hotels: list[dict[str, Any]] = []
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
            web_sources = next_interrupt.get("web_sources") or []
        else:
            reply_text = state_values.get("final_response") or "Done."
            interrupt_type = None
            options = []
            if intent == "flight_booking" and booking_status == "completed":
                flights = state_values.get("flight_options") or []
                web_sources = (state_values.get("availability_info") or {}).get("web_sources") or []

        spec = DOMAIN_REGISTRY.get(intent) if intent else None

        return jsonify(
            {
                "thread_id": thread_id,
                "reply": reply_text,
                "interrupt_type": interrupt_type,
                "options": options,
                "tap_controls": tap_controls,
                "flights": flights,
                "hotels": hotels,
                "web_sources": web_sources,
                "intent": intent,
                "intent_display": spec.display_name if spec else None,
                "slots": state_values.get("slots") or {},
                "missing_slots": state_values.get("missing_slots") or [],
                "tools_used": state_values.get("tools_used") or [],
                "booking_status": state_values.get("booking_status"),
                "booking_result": state_values.get("booking_result"),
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

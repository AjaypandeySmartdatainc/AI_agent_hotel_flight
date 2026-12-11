"""LangGraph StateGraph assembly and runtime helpers for the interactive booking agent."""

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.db import BookingDatabase, SqliteCheckpointSaver, get_database, use_database

from agent.llm import GeminiAnalyzer, IntentAnalyzer
from agent.nodes import (
    build_nodes,
    route_after_availability,
    route_after_confirm,
    route_after_intent,
    route_after_selection,
    route_after_slots,
)
from agent.state import AgentState
from agent.tools import AVAILABILITY_TOOLS, BOOKING_TOOLS, UTILITY_TOOLS


def make_initial_state(user_message: str) -> dict[str, Any]:
    """Create a fresh AgentState payload for a new booking or weather conversation."""
    return {
        "messages": [HumanMessage(content=user_message)],
        "intent": None,
        "intent_confidence": 0.0,
        "candidate_intents": [],
        "slots": {},
        "missing_slots": [],
        "slot_errors": {},
        "clarification_attempts": 0,
        "slot_attempts": 0,
        "availability_info": None,
        "flight_options": [],
        "hotel_options": [],
        "tools_used": [],
        "confirmation_reply": None,
        "booking_status": "collecting",
        "booking_result": None,
        "final_response": None,
    }


def get_pending_interrupt(graph: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the active interrupt payload for a thread, or None if not paused."""
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            payload = task.interrupts[0].value
            return payload if isinstance(payload, dict) else {"question": str(payload)}
    return None


def build_graph(
    analyzer: IntentAnalyzer | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    db: BookingDatabase | None = None,
    db_path: str | Path | None = None,
):
    """Compile and return the interactive booking & weather StateGraph with SQLite persistence."""
    active_analyzer = analyzer or GeminiAnalyzer()
    if db is not None:
        active_db = db
    elif isinstance(checkpointer, SqliteCheckpointSaver):
        active_db = checkpointer.db
    else:
        active_db = get_database(db_path)

    active_checkpointer = checkpointer or SqliteCheckpointSaver(db=active_db)
    nodes = build_nodes(active_analyzer, db=active_db)

    workflow = StateGraph(AgentState)
    for name, fn in nodes.items():
        workflow.add_node(name, fn)

    def _make_tool_node(tools: list[Any]):
        node = ToolNode(tools)

        def _invoke_with_db(state: AgentState, config: RunnableConfig) -> Any:
            with use_database(active_db):
                return node.invoke(state, config)

        return _invoke_with_db

    workflow.add_node("availability_tools", _make_tool_node(AVAILABILITY_TOOLS))
    workflow.add_node("booking_tools", _make_tool_node(BOOKING_TOOLS))
    workflow.add_node("utility_tools", _make_tool_node(UTILITY_TOOLS))

    workflow.add_edge(START, "understand_intent")
    workflow.add_conditional_edges(
        "understand_intent",
        route_after_intent,
        {
            "greet_user": "greet_user",
            "clarify_intent": "clarify_intent",
            "extract_and_validate_slots": "extract_and_validate_slots",
            "cancel_booking": "cancel_booking",
            "fallback_response": "fallback_response",
        },
    )
    workflow.add_edge("greet_user", "understand_intent")
    workflow.add_edge("clarify_intent", "understand_intent")

    workflow.add_conditional_edges(
        "extract_and_validate_slots",
        route_after_slots,
        {
            "ask_for_slots": "ask_for_slots",
            "prepare_utility_call": "prepare_utility_call",
            "prepare_availability_check": "prepare_availability_check",
            "fallback_response": "fallback_response",
        },
    )
    workflow.add_edge("ask_for_slots", "understand_intent")

    workflow.add_edge("prepare_utility_call", "utility_tools")
    workflow.add_edge("utility_tools", "finalize_weather")
    workflow.add_edge("finalize_weather", END)

    workflow.add_edge("prepare_availability_check", "availability_tools")
    workflow.add_edge("availability_tools", "process_availability")
    workflow.add_conditional_edges(
        "process_availability",
        route_after_availability,
        {
            "finalize_flight_search": "finalize_flight_search",
            "select_option": "select_option",
            "confirm_booking": "confirm_booking",
        },
    )
    workflow.add_edge("finalize_flight_search", END)
    workflow.add_conditional_edges(
        "select_option",
        route_after_selection,
        {
            "confirm_booking": "confirm_booking",
            "cancel_booking": "cancel_booking",
            "understand_intent": "understand_intent",
        },
    )

    workflow.add_edge("confirm_booking", "parse_confirmation")
    workflow.add_conditional_edges(
        "parse_confirmation",
        route_after_confirm,
        {
            "prepare_booking_call": "prepare_booking_call",
            "cancel_booking": "cancel_booking",
            "understand_intent": "understand_intent",
        },
    )

    workflow.add_edge("prepare_booking_call", "booking_tools")
    workflow.add_edge("booking_tools", "finalize_booking")
    workflow.add_edge("finalize_booking", END)
    workflow.add_edge("cancel_booking", END)
    workflow.add_edge("fallback_response", END)

    return workflow.compile(checkpointer=active_checkpointer)

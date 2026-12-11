"""LangGraph state definition for the interactive booking and utility agent."""

from typing import Annotated, Any, Literal, Optional
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

IntentType = Literal[
    "greeting",
    "hotel_booking",
    "clinical_appointment",
    "meeting_room",
    "flight_booking",
    "weather",
    "cancel",
    "ambiguous",
    "out_of_scope",
]

BookingStatus = Literal[
    "collecting",
    "selecting_flight",
    "selecting_hotel",
    "awaiting_confirmation",
    "confirmed",
    "cancelled",
    "completed",
]


class AgentState(TypedDict):
    """Shared graph state persisted across conversational turns via checkpointer."""

    messages: Annotated[list[AnyMessage], add_messages]
    intent: Optional[IntentType]
    intent_confidence: float
    candidate_intents: list[str]
    slots: dict[str, Any]
    missing_slots: list[str]
    slot_errors: dict[str, str]
    clarification_attempts: int
    slot_attempts: int
    availability_info: Optional[dict[str, Any]]
    flight_options: list[dict[str, Any]]
    hotel_options: list[dict[str, Any]]
    tools_used: list[str]
    confirmation_reply: Optional[str]
    booking_status: BookingStatus
    booking_result: Optional[dict[str, Any]]
    final_response: Optional[str]

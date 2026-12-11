"""Gemini LLM factory, tool-binding helpers, and analyzer protocols."""

import os
from typing import Any, Protocol
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.schemas import ConfirmationDecision, IntentAnalysis
from agent.tools import AVAILABILITY_TOOLS, BOOKING_TOOLS, UTILITY_TOOLS

AVAILABILITY_TOOL_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "hotel_booking": (
        "check_hotel_availability",
        ("location", "check_in_date", "check_out_date", "guests", "preference"),
    ),
    "clinical_appointment": (
        "find_clinical_slots",
        ("specialty_or_doctor", "preferred_date"),
    ),
    "meeting_room": (
        "check_meeting_room_availability",
        ("date", "start_time", "duration_minutes", "capacity"),
    ),
    "flight_booking": (
        "search_flights_tool",
        ("origin", "destination", "departure_date", "cabin_class", "preference", "passengers"),
    ),
}

BOOKING_TOOL_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "hotel_booking": (
        "book_hotel_room_tool",
        (
            "location",
            "check_in_date",
            "check_out_date",
            "guests",
            "preference",
            "room_type",
            "selected_hotel",
        ),
    ),
    "clinical_appointment": (
        "book_clinical_appointment_tool",
        ("specialty_or_doctor", "preferred_date", "patient_name", "time_preference", "reason"),
    ),
    "meeting_room": (
        "book_meeting_room_tool",
        ("date", "start_time", "duration_minutes", "capacity", "av_equipment"),
    ),
    "flight_booking": (
        "book_flight_tool",
        (
            "origin",
            "destination",
            "departure_date",
            "cabin_class",
            "preference",
            "passengers",
            "selected_flight",
        ),
    ),
}

UTILITY_TOOL_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "weather": ("get_weather_tool", ("location", "date")),
}


def filter_conversational_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Strip ToolMessage and tool-call-only AIMessages before non-tool LLM calls."""
    filtered: list[AnyMessage] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            continue
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None) and not msg.content:
            continue
        filtered.append(msg)
    return filtered


def build_tool_call_message(
    intent: str,
    slots: dict[str, Any],
    tool_map: dict[str, tuple[str, tuple[str, ...]]],
) -> AIMessage:
    """Create a deterministic AIMessage with a single LangChain tool_call."""
    tool_name, arg_keys = tool_map[intent]
    args = {k: slots[k] for k in arg_keys if k in slots and slots[k] is not None}
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": args,
                "id": f"call_{uuid4().hex[:12]}",
                "type": "tool_call",
            }
        ],
    )


def _select_valid_tool_response(
    response: AIMessage,
    intent: str,
    slots: dict[str, Any],
    tool_map: dict[str, tuple[str, tuple[str, ...]]],
) -> AIMessage:
    """Ensure the LLM produced a single tool call matching the active domain."""
    expected_name = tool_map[intent][0]
    tool_calls = getattr(response, "tool_calls", None) or []
    if len(tool_calls) == 1 and tool_calls[0].get("name") == expected_name:
        return response
    return build_tool_call_message(intent, slots, tool_map)


class IntentAnalyzer(Protocol):
    """Protocol for intent analysis, confirmation parsing, and tool call planning."""

    def analyze(
        self,
        messages: list[AnyMessage],
        current_intent: str | None,
        current_slots: dict,
    ) -> IntentAnalysis: ...

    def parse_confirmation(self, reply: str, summary: str) -> ConfirmationDecision: ...

    def plan_availability_check(self, intent: str, slots: dict[str, Any]) -> AIMessage: ...

    def plan_booking_call(self, intent: str, slots: dict[str, Any]) -> AIMessage: ...

    def plan_utility_call(self, intent: str, slots: dict[str, Any]) -> AIMessage: ...


class GeminiAnalyzer:
    """Production IntentAnalyzer backed by Google Gemini via langchain-google-genai."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        load_dotenv()
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Missing Gemini API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment or .env file."
            )
        resolved_model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._llm = ChatGoogleGenerativeAI(
            model=resolved_model,
            google_api_key=resolved_key,
            temperature=temperature,
        )
        self._intent_llm = self._llm.with_structured_output(IntentAnalysis)
        self._confirm_llm = self._llm.with_structured_output(ConfirmationDecision)
        self._availability_llm = self._llm.bind_tools(AVAILABILITY_TOOLS, tool_choice="any")
        self._booking_llm = self._llm.bind_tools(BOOKING_TOOLS, tool_choice="any")
        self._utility_llm = self._llm.bind_tools(UTILITY_TOOLS, tool_choice="any")

    def analyze(
        self,
        messages: list[AnyMessage],
        current_intent: str | None,
        current_slots: dict,
    ) -> IntentAnalysis:
        from agent.prompts import build_intent_system_prompt

        system_prompt = build_intent_system_prompt(current_intent, current_slots)
        clean_messages = filter_conversational_messages(messages)
        return self._intent_llm.invoke([SystemMessage(content=system_prompt), *clean_messages])

    def parse_confirmation(self, reply: str, summary: str) -> ConfirmationDecision:
        from agent.prompts import CONFIRMATION_SYSTEM_PROMPT

        prompt = (
            f"Booking summary shown to user:\n{summary}\n\n"
            f"User reply:\n{reply}"
        )
        return self._confirm_llm.invoke(
            [SystemMessage(content=CONFIRMATION_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )

    def plan_availability_check(self, intent: str, slots: dict[str, Any]) -> AIMessage:
        expected_name = AVAILABILITY_TOOL_MAP[intent][0]
        prompt = (
            f"Call the `{expected_name}` tool for intent '{intent}' "
            f"using these verified parameters: {slots}"
        )
        response = self._availability_llm.invoke([HumanMessage(content=prompt)])
        return _select_valid_tool_response(response, intent, slots, AVAILABILITY_TOOL_MAP)

    def plan_booking_call(self, intent: str, slots: dict[str, Any]) -> AIMessage:
        expected_name = BOOKING_TOOL_MAP[intent][0]
        prompt = (
            f"Call the `{expected_name}` tool for confirmed intent '{intent}' "
            f"using these verified parameters: {slots}"
        )
        response = self._booking_llm.invoke([HumanMessage(content=prompt)])
        return _select_valid_tool_response(response, intent, slots, BOOKING_TOOL_MAP)

    def plan_utility_call(self, intent: str, slots: dict[str, Any]) -> AIMessage:
        expected_name = UTILITY_TOOL_MAP[intent][0]
        prompt = (
            f"Call the `{expected_name}` tool for intent '{intent}' "
            f"using these verified parameters: {slots}"
        )
        response = self._utility_llm.invoke([HumanMessage(content=prompt)])
        return _select_valid_tool_response(response, intent, slots, UTILITY_TOOL_MAP)

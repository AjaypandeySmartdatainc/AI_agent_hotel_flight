"""End-to-end LangGraph flow tests using a deterministic scripted analyzer."""

from collections import deque

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from agent.graph import build_graph, make_initial_state
from agent.llm import (
    AVAILABILITY_TOOL_MAP,
    BOOKING_TOOL_MAP,
    UTILITY_TOOL_MAP,
    _select_valid_tool_response,
    build_tool_call_message,
    filter_conversational_messages,
)
from agent.schemas import ConfirmationDecision, IntentAnalysis, SlotEntry


class ScriptedAnalyzer:
    """Deterministic test double implementing IntentAnalyzer."""

    def __init__(
        self,
        analyses: list[IntentAnalysis],
        confirmations: list[ConfirmationDecision] | None = None,
    ) -> None:
        self._analyses = deque(analyses)
        self._confirmations = deque(confirmations or [])

    def analyze(
        self,
        messages: list[AnyMessage],
        current_intent: str | None,
        current_slots: dict,
    ) -> IntentAnalysis:
        assert self._analyses, f"Unexpected analyze call with messages={messages}"
        return self._analyses.popleft()

    def parse_confirmation(self, reply: str, summary: str) -> ConfirmationDecision:
        if self._confirmations:
            return self._confirmations.popleft()
        lower = reply.lower()
        if "cancel" in lower or "no" == lower.strip():
            return ConfirmationDecision(action="cancel")
        if "change" in lower or "edit" in lower:
            return ConfirmationDecision(action="edit", edit_note=reply)
        return ConfirmationDecision(action="confirm")

    def plan_availability_check(self, intent: str, slots: dict) -> AIMessage:
        return build_tool_call_message(intent, slots, AVAILABILITY_TOOL_MAP)

    def plan_booking_call(self, intent: str, slots: dict) -> AIMessage:
        return build_tool_call_message(intent, slots, BOOKING_TOOL_MAP)

    def plan_utility_call(self, intent: str, slots: dict) -> AIMessage:
        return build_tool_call_message(intent, slots, UTILITY_TOOL_MAP)


def _initial_state(text: str) -> dict:
    return make_initial_state(text)


def _pending_interrupt(graph, config: dict) -> dict:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return {}


def test_ambiguous_room_disambiguates_to_hotel_booking() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="ambiguous",
                confidence=0.35,
                candidate_intents=["hotel_booking", "clinical_appointment", "meeting_room"],
                extracted_slots=[],
            ),
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.95,
                extracted_slots=[],
            ),
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.98,
                extracted_slots=[
                    SlotEntry(name="location", value="Mumbai"),
                    SlotEntry(name="check_in_date", value="2026-12-20"),
                ],
            ),
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.99,
                extracted_slots=[
                    SlotEntry(name="check_out_date", value="2026-12-22"),
                    SlotEntry(name="guests", value="2"),
                    SlotEntry(name="preference", value="Low Price"),
                ],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    config = {"configurable": {"thread_id": "test-hotel-1"}}

    graph.invoke(_initial_state("Book me a room"), config)
    intr1 = _pending_interrupt(graph, config)
    assert intr1["type"] == "intent_clarification"
    assert len(intr1["options"]) == 3

    graph.invoke(Command(resume="I need a hotel room"), config)
    intr2 = _pending_interrupt(graph, config)
    assert intr2["type"] == "slot_filling"
    assert intr2["missing_slots"] == ["location", "check_in_date"]

    graph.invoke(Command(resume="Mumbai starting 2026-12-20"), config)
    intr3 = _pending_interrupt(graph, config)
    assert intr3["type"] == "slot_filling"
    assert intr3["missing_slots"] == ["check_out_date", "guests", "preference"]
    assert [c["field"] for c in intr3["tap_controls"]] == ["check_out_date", "guests", "preference"]

    graph.invoke(Command(resume="Check out 2026-12-22, 2 guests, Low Price"), config)
    intr_hotel = _pending_interrupt(graph, config)
    assert intr_hotel["type"] == "hotel_selection"
    assert intr_hotel["hotels"][0]["tag"] == "Low Price"
    assert intr_hotel["hotels"][0]["url"].startswith("http")

    graph.invoke(Command(resume="HTL-BUDGET"), config)
    intr4 = _pending_interrupt(graph, config)
    assert intr4["type"] == "confirmation"
    assert "Mumbai" in intr4["question"]

    result = graph.invoke(Command(resume="confirm"), config)
    assert result["booking_status"] == "completed"
    assert result["booking_result"]["confirmation_id"].startswith("HTL-")
    assert result["booking_result"]["details"]["guests"] == 2
    assert result["tools_used"] == ["check_hotel_availability", "book_hotel_room_tool"]


def test_ambiguous_room_disambiguates_to_clinical_appointment() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="ambiguous",
                confidence=0.4,
                candidate_intents=["hotel_booking", "clinical_appointment"],
            ),
            IntentAnalysis(
                intent="clinical_appointment",
                confidence=0.92,
                extracted_slots=[
                    SlotEntry(name="specialty_or_doctor", value="Dr. Rao (Cardiology)"),
                    SlotEntry(name="preferred_date", value="2026-12-15"),
                    SlotEntry(name="patient_name", value="Alex Patel"),
                ],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    config = {"configurable": {"thread_id": "test-clinical-1"}}

    graph.invoke(_initial_state("Book me a room"), config)
    assert _pending_interrupt(graph, config)["type"] == "intent_clarification"

    graph.invoke(
        Command(resume="A clinical appointment with Dr. Rao for Alex Patel on 2026-12-15"),
        config,
    )
    intr = _pending_interrupt(graph, config)
    assert intr["type"] == "confirmation"
    assert intr["intent"] == "clinical_appointment"

    result = graph.invoke(Command(resume="yes, book it"), config)
    assert result["booking_status"] == "completed"
    assert result["booking_result"]["confirmation_id"].startswith("CLN-")


def test_direct_meeting_room_skips_clarification_and_slot_prompts() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="meeting_room",
                confidence=0.97,
                extracted_slots=[
                    SlotEntry(name="date", value="2026-12-14"),
                    SlotEntry(name="start_time", value="14:00"),
                    SlotEntry(name="duration_minutes", value="60 minutes"),
                    SlotEntry(name="capacity", value="6"),
                ],
            )
        ]
    )
    graph = build_graph(analyzer=analyzer)
    config = {"configurable": {"thread_id": "test-meeting-1"}}

    graph.invoke(
        _initial_state("Book a meeting room for 6 people on 2026-12-14 at 14:00 for 60 minutes"),
        config,
    )
    intr = _pending_interrupt(graph, config)
    assert intr["type"] == "confirmation"
    assert intr["slots"]["duration_minutes"] == 60

    result = graph.invoke(Command(resume="confirm"), config)
    assert result["booking_status"] == "completed"
    assert result["booking_result"]["confirmation_id"].startswith("MTG-")


def test_mid_conversation_intent_switch_resets_incompatible_slots() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.9,
                extracted_slots=[SlotEntry(name="location", value="Pune")],
            ),
            IntentAnalysis(
                intent="clinical_appointment",
                confidence=0.95,
                extracted_slots=[
                    SlotEntry(name="specialty_or_doctor", value="Dr. Mehta"),
                    SlotEntry(name="preferred_date", value="2026-12-18"),
                    SlotEntry(name="patient_name", value="Priya Sharma"),
                ],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    config = {"configurable": {"thread_id": "test-switch-1"}}

    graph.invoke(_initial_state("Book a hotel room in Pune"), config)
    assert _pending_interrupt(graph, config)["type"] == "slot_filling"

    graph.invoke(
        Command(resume="Actually I meant a clinical appointment with Dr. Mehta on 2026-12-18 for Priya Sharma"),
        config,
    )
    intr = _pending_interrupt(graph, config)
    assert intr["type"] == "confirmation"
    assert intr["intent"] == "clinical_appointment"
    assert "location" not in intr["slots"]


def test_edit_and_cancel_at_confirmation() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.95,
                extracted_slots=[
                    SlotEntry(name="location", value="Goa"),
                    SlotEntry(name="check_in_date", value="2026-12-24"),
                    SlotEntry(name="check_out_date", value="2026-12-26"),
                    SlotEntry(name="guests", value="2"),
                    SlotEntry(name="preference", value="High Price"),
                ],
            ),
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.98,
                extracted_slots=[SlotEntry(name="guests", value="4")],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)

    # Edit flow
    cfg_edit = {"configurable": {"thread_id": "test-edit-1"}}
    graph.invoke(_initial_state("Hotel in Goa Dec 24-26 for 2 guests High Price"), cfg_edit)
    assert _pending_interrupt(graph, cfg_edit)["type"] == "hotel_selection"
    graph.invoke(Command(resume="HTL-LUXURY"), cfg_edit)
    assert _pending_interrupt(graph, cfg_edit)["slots"]["guests"] == 2

    graph.invoke(Command(resume="change guests to 4"), cfg_edit)
    assert _pending_interrupt(graph, cfg_edit)["type"] == "hotel_selection"
    graph.invoke(Command(resume="HTL-LUXURY"), cfg_edit)
    intr2 = _pending_interrupt(graph, cfg_edit)
    assert intr2["type"] == "confirmation"
    assert intr2["slots"]["guests"] == 4

    result_cancel = graph.invoke(Command(resume="cancel"), cfg_edit)
    assert result_cancel["booking_status"] == "cancelled"
    assert result_cancel["booking_result"] is None


def test_out_of_scope_and_max_clarification_fallback() -> None:
    # Out of scope
    oos_graph = build_graph(
        analyzer=ScriptedAnalyzer(
            analyses=[IntentAnalysis(intent="out_of_scope", confidence=0.95)]
        )
    )
    res = oos_graph.invoke(
        _initial_state("What is the weather in Tokyo?"),
        {"configurable": {"thread_id": "test-oos"}},
    )
    assert res["booking_status"] == "cancelled"
    assert "hotel rooms" in res["final_response"].lower()

    # Max clarifications (3)
    ambiguous = IntentAnalysis(intent="ambiguous", confidence=0.2)
    max_graph = build_graph(analyzer=ScriptedAnalyzer(analyses=[ambiguous] * 4))
    cfg = {"configurable": {"thread_id": "test-max-clarify"}}
    max_graph.invoke(_initial_state("book"), cfg)
    max_graph.invoke(Command(resume="room"), cfg)
    max_graph.invoke(Command(resume="any room"), cfg)
    final_res = max_graph.invoke(Command(resume="still unsure"), cfg)
    assert final_res["booking_status"] == "cancelled"
    assert "still unsure" in final_res["final_response"].lower()


def test_greeting_then_booking_flow() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(intent="greeting", confidence=0.98),
            IntentAnalysis(
                intent="ambiguous",
                confidence=0.35,
                candidate_intents=["hotel_booking", "clinical_appointment", "meeting_room"],
            ),
            IntentAnalysis(
                intent="meeting_room",
                confidence=0.96,
                extracted_slots=[
                    SlotEntry(name="date", value="2026-12-16"),
                    SlotEntry(name="start_time", value="10:00"),
                    SlotEntry(name="duration_minutes", value="45"),
                    SlotEntry(name="capacity", value="4"),
                ],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    cfg = {"configurable": {"thread_id": "test-greeting-1"}}

    graph.invoke(_initial_state("hi"), cfg)
    intr1 = _pending_interrupt(graph, cfg)
    assert intr1["type"] == "greeting"
    assert "how can i help" in intr1["question"].lower()

    graph.invoke(Command(resume="book me a room"), cfg)
    intr2 = _pending_interrupt(graph, cfg)
    assert intr2["type"] == "intent_clarification"

    graph.invoke(
        Command(resume="meeting room on 2026-12-16 at 10:00 for 45 mins for 4 people"),
        cfg,
    )
    intr3 = _pending_interrupt(graph, cfg)
    assert intr3["type"] == "confirmation"

    res = graph.invoke(Command(resume="confirm"), cfg)
    assert res["booking_status"] == "completed"
    assert res["booking_result"]["confirmation_id"].startswith("MTG-")


def test_invalid_slot_value_triggers_reprompt() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.95,
                extracted_slots=[
                    SlotEntry(name="location", value="Delhi"),
                    SlotEntry(name="check_in_date", value="2026-12-20"),
                    SlotEntry(name="check_out_date", value="2026-12-22"),
                    SlotEntry(name="guests", value="0"),  # invalid: ge=1
                    SlotEntry(name="preference", value="Popular"),
                ],
            ),
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.98,
                extracted_slots=[SlotEntry(name="guests", value="2 guests")],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    cfg = {"configurable": {"thread_id": "test-invalid-slot"}}

    graph.invoke(_initial_state("Hotel in Delhi Dec 20-22 for 0 guests"), cfg)
    intr = _pending_interrupt(graph, cfg)
    assert intr["type"] == "slot_filling"
    assert intr["missing_slots"] == ["guests"]

    graph.invoke(Command(resume="2 guests"), cfg)
    assert _pending_interrupt(graph, cfg)["type"] == "hotel_selection"
    graph.invoke(Command(resume="HTL-POPULAR"), cfg)
    intr2 = _pending_interrupt(graph, cfg)
    assert intr2["type"] == "confirmation"
    assert intr2["slots"]["guests"] == 2


def test_hotel_checkout_before_checkin_reprompts() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.95,
                extracted_slots=[
                    SlotEntry(name="location", value="Goa"),
                    SlotEntry(name="check_in_date", value="2026-12-25"),
                    SlotEntry(name="check_out_date", value="2026-12-20"),
                    SlotEntry(name="guests", value="2"),
                    SlotEntry(name="preference", value="Low Price"),
                ],
            ),
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.97,
                extracted_slots=[SlotEntry(name="check_out_date", value="2026-12-28")],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    cfg = {"configurable": {"thread_id": "test-date-order"}}

    graph.invoke(_initial_state("Hotel in Goa Dec 25 to Dec 20 for 2"), cfg)
    intr = _pending_interrupt(graph, cfg)
    assert intr["type"] == "slot_filling"
    assert "check_out_date" in intr["missing_slots"]

    graph.invoke(Command(resume="Check out 2026-12-28"), cfg)
    assert _pending_interrupt(graph, cfg)["type"] == "hotel_selection"
    graph.invoke(Command(resume="HTL-BUDGET"), cfg)
    intr2 = _pending_interrupt(graph, cfg)
    assert intr2["type"] == "confirmation"
    assert intr2["slots"]["check_out_date"] == "2026-12-28"


def test_flight_booking_tap_controls_search_and_selection(monkeypatch) -> None:
    class _FakeSearchResp:
        status_code = 200
        text = (
            '<div class="result">'
            '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fflights">Delhi to Mumbai Flights</a>'
            '<a class="result__snippet">Compare cheapest Economy fares from Delhi to Mumbai.</a>'
            "</div>"
        )

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None):
            return _FakeSearchResp()

    monkeypatch.setattr("agent.services.httpx.Client", _FakeClient)
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="flight_booking",
                confidence=0.95,
                extracted_slots=[
                    SlotEntry(name="origin", value="Delhi"),
                    SlotEntry(name="destination", value="Mumbai"),
                ],
            ),
            IntentAnalysis(
                intent="flight_booking",
                confidence=0.98,
                extracted_slots=[
                    SlotEntry(name="departure_date", value="2026-12-20"),
                    SlotEntry(name="cabin_class", value="Economy"),
                    SlotEntry(name="preference", value="Cheapest"),
                    SlotEntry(name="passengers", value="2"),
                ],
            ),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    cfg = {"configurable": {"thread_id": "test-flight-1"}}

    graph.invoke(_initial_state("Book a flight from Delhi to Mumbai"), cfg)
    intr1 = _pending_interrupt(graph, cfg)
    assert intr1["type"] == "slot_filling"
    tap_fields = [c["field"] for c in intr1["tap_controls"]]
    assert tap_fields == ["departure_date", "cabin_class", "preference", "passengers"]

    graph.invoke(
        Command(
            resume="Departure Date: 2026-12-20, Flight Class: Economy, Flight Priority: Cheapest, Passengers: 2"
        ),
        cfg,
    )
    intr2 = _pending_interrupt(graph, cfg)
    assert intr2["type"] == "flight_selection"
    assert len(intr2["flights"]) == 3
    assert intr2["flights"][0]["tag"] == "Cheapest"
    assert intr2["web_sources"][0]["url"] == "https://example.com/flights"

    graph.invoke(Command(resume="6E-204"), cfg)
    intr3 = _pending_interrupt(graph, cfg)
    assert intr3["type"] == "confirmation"
    assert "6E-204" in intr3["slots"]["selected_flight"]

    res = graph.invoke(Command(resume="confirm"), cfg)
    assert res["booking_status"] == "completed"
    assert res["booking_result"]["confirmation_id"].startswith("FLT-")
    assert res["tools_used"] == ["search_flights_tool", "book_flight_tool"]


def test_weather_tool_flow(monkeypatch) -> None:
    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None):
            if "geocoding" in url:
                return _FakeResp(
                    {"results": [{"name": "Mumbai", "country": "India", "latitude": 19.07, "longitude": 72.87}]}
                )
            return _FakeResp(
                {
                    "current": {
                        "temperature_2m": 29.5,
                        "apparent_temperature": 31.0,
                        "relative_humidity_2m": 62,
                        "weather_code": 1,
                        "wind_speed_10m": 12.4,
                    },
                    "daily": {
                        "time": ["2026-12-11"],
                        "temperature_2m_max": [31.2],
                        "temperature_2m_min": [23.4],
                        "precipitation_probability_max": [5],
                    },
                }
            )

    monkeypatch.setattr("agent.services.httpx.Client", _FakeClient)

    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(
                intent="weather",
                confidence=0.98,
                extracted_slots=[SlotEntry(name="location", value="Mumbai")],
            )
        ]
    )
    graph = build_graph(analyzer=analyzer)
    res = graph.invoke(
        _initial_state("What is the weather in Mumbai?"),
        {"configurable": {"thread_id": "test-weather-1"}},
    )
    assert res["booking_status"] == "completed"
    assert res["tools_used"] == ["get_weather_tool"]
    assert "Mumbai, India" in res["final_response"]
    assert "29.5°C" in res["final_response"]


def test_message_filtering_and_tool_response_guard() -> None:
    msgs = [
        HumanMessage(content="Book hotel"),
        AIMessage(content="", tool_calls=[{"name": "check_hotel_availability", "args": {}, "id": "1"}]),
        ToolMessage(content='{"available": true}', tool_call_id="1", name="check_hotel_availability"),
        AIMessage(content="Confirm?"),
    ]
    cleaned = filter_conversational_messages(msgs)
    assert [m.content for m in cleaned] == ["Book hotel", "Confirm?"]

    wrong_tool = AIMessage(content="", tool_calls=[{"name": "wrong_tool", "args": {}, "id": "2"}])
    repaired = _select_valid_tool_response(
        wrong_tool,
        "hotel_booking",
        {"location": "Delhi", "check_in_date": "2026-12-20", "check_out_date": "2026-12-22", "guests": 2},
        AVAILABILITY_TOOL_MAP,
    )
    assert repaired.tool_calls[0]["name"] == "check_hotel_availability"


def test_mid_flow_cancel_intent_routes_to_cancel_booking() -> None:
    analyzer = ScriptedAnalyzer(
        analyses=[
            IntentAnalysis(intent="flight_booking", confidence=0.95),
            IntentAnalysis(intent="cancel", confidence=0.95),
        ]
    )
    graph = build_graph(analyzer=analyzer)
    cfg = {"configurable": {"thread_id": "test-mid-cancel"}}

    graph.invoke(_initial_state("flight"), cfg)
    assert _pending_interrupt(graph, cfg)["type"] == "slot_filling"

    res = graph.invoke(Command(resume="don't want to go"), cfg)
    assert res["booking_status"] == "cancelled"
    assert "cancelled" in res["final_response"].lower()

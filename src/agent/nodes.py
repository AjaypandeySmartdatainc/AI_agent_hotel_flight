"""LangGraph node implementations and conditional routing functions."""

import json
from datetime import date, timedelta
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import ValidationError

from agent.db import BookingDatabase, get_database
from agent.llm import IntentAnalyzer
from agent.schemas import DOMAIN_REGISTRY, SUPPORTED_INTENTS
from agent.state import AgentState

CONFIDENCE_THRESHOLD = 0.70
MAX_CLARIFICATION_ATTEMPTS = 3
MAX_SLOT_ATTEMPTS = 6

FLIGHT_TAP_FIELDS = ("departure_date", "cabin_class", "preference", "passengers")
HOTEL_TAP_FIELDS = ("check_in_date", "check_out_date", "guests", "preference")


def _build_tap_controls(
    intent: str,
    missing_fields: list[str],
    current_slots: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build interactive tap-tap selector specs for missing flight or hotel fields."""
    today = date.today()
    tomorrow = (today + timedelta(days=1)).isoformat()
    next_day = (today + timedelta(days=2)).isoformat()
    weekend_offset = (5 - today.weekday()) % 7 or 7
    weekend = (today + timedelta(days=weekend_offset)).isoformat()
    if weekend == tomorrow:
        weekend = (today + timedelta(days=weekend_offset + 1)).isoformat()
    next_week = (today + timedelta(days=7)).isoformat()

    check_in_raw = str((current_slots or {}).get("check_in_date") or "").strip()
    try:
        parsed_ci = date.fromisoformat(check_in_raw) if check_in_raw else None
    except ValueError:
        parsed_ci = None

    if parsed_ci is not None:
        co_min = (parsed_ci + timedelta(days=1)).isoformat()
        co_2 = (parsed_ci + timedelta(days=2)).isoformat()
        co_3 = (parsed_ci + timedelta(days=3)).isoformat()
        co_options = [
            {"label": f"1 Night ({co_min})", "value": co_min},
            {"label": f"2 Nights ({co_2})", "value": co_2},
            {"label": f"3 Nights ({co_3})", "value": co_3},
        ]
    else:
        co_min = tomorrow
        co_options = [
            {"label": f"Next Day ({next_day})", "value": next_day},
            {"label": f"Next Week ({next_week})", "value": next_week},
        ]

    common_specs: dict[str, dict[str, Any]] = {
        "departure_date": {
            "field": "departure_date",
            "label": "Departure Date",
            "input_type": "date",
            "min_date": today.isoformat(),
            "options": [
                {"label": f"Tomorrow ({tomorrow})", "value": tomorrow},
                {"label": f"Weekend ({weekend})", "value": weekend},
                {"label": f"Next Week ({next_week})", "value": next_week},
            ],
        },
        "cabin_class": {
            "field": "cabin_class",
            "label": "Flight Class",
            "input_type": "chips",
            "options": [
                {"label": "Economy", "value": "Economy"},
                {"label": "Premium Economy", "value": "Premium Economy"},
                {"label": "Business", "value": "Business"},
                {"label": "First", "value": "First"},
            ],
        },
        "passengers": {
            "field": "passengers",
            "label": "Passengers",
            "input_type": "chips",
            "options": [
                {"label": "1 Passenger", "value": "1"},
                {"label": "2 Passengers", "value": "2"},
                {"label": "3 Passengers", "value": "3"},
                {"label": "4 Passengers", "value": "4"},
            ],
        },
        "check_in_date": {
            "field": "check_in_date",
            "label": "Check-in Date",
            "input_type": "date",
            "min_date": today.isoformat(),
            "options": [
                {"label": f"Tomorrow ({tomorrow})", "value": tomorrow},
                {"label": f"Weekend ({weekend})", "value": weekend},
            ],
        },
        "check_out_date": {
            "field": "check_out_date",
            "label": "Check-out Date",
            "input_type": "date",
            "min_date": co_min,
            "options": co_options,
        },
        "guests": {
            "field": "guests",
            "label": "Guests",
            "input_type": "chips",
            "options": [
                {"label": "1 Guest", "value": "1"},
                {"label": "2 Guests", "value": "2"},
                {"label": "3 Guests", "value": "3"},
                {"label": "4 Guests", "value": "4"},
            ],
        },
    }

    if intent == "flight_booking":
        common_specs["preference"] = {
            "field": "preference",
            "label": "Flight Priority",
            "input_type": "chips",
            "options": [
                {"label": "Cheapest", "value": "Cheapest"},
                {"label": "Popular", "value": "Popular"},
                {"label": "Fastest", "value": "Fastest"},
                {"label": "Direct", "value": "Direct"},
            ],
        }
    elif intent == "hotel_booking":
        common_specs["preference"] = {
            "field": "preference",
            "label": "Hotel Price Tier",
            "input_type": "chips",
            "options": [
                {"label": "Low Price", "value": "Low Price"},
                {"label": "Popular", "value": "Popular"},
                {"label": "Mid-Range", "value": "Mid-Range"},
                {"label": "High Price", "value": "High Price"},
            ],
        }

    return [common_specs[f] for f in missing_fields if f in common_specs]


def _format_booking_summary(
    intent: str,
    slots: dict[str, Any],
    availability_info: dict[str, Any] | None = None,
) -> str:
    """Create a deterministic human-readable booking summary for confirmation."""
    spec = DOMAIN_REGISTRY[intent]
    lines = [f"Please confirm your **{spec.display_name}** details:"]
    for field_name in spec.schema.model_fields:
        if field_name in slots and slots[field_name] not in (None, ""):
            label = spec.field_prompts.get(field_name, field_name.replace("_", " "))
            lines.append(f"- {label.capitalize()}: {slots[field_name]}")
    if availability_info and availability_info.get("note"):
        lines.append(f"\nAvailability check: {availability_info['note']}")
    clinical_options = (availability_info or {}).get("clinical_options") or []
    if clinical_options:
        lines.append("\n**Matched Doctors & Hospitals:**")
        for opt in clinical_options:
            lines.append(
                f"- {opt['doctor_name']} · {opt['hospital_name']} ({opt['consultation_fee']}) — {opt['url']}"
            )
    disease_sources = (availability_info or {}).get("disease_sources") or []
    if disease_sources:
        lines.append("\n**Disease & Care Resources:**")
        for src in disease_sources:
            lines.append(f"- {src['title']}: {src['url']}")
    lines.append("\nReply with 'confirm' to book, tell me what to change, or 'cancel' to stop.")
    return "\n".join(lines)


def _format_slot_list(items: list[str]) -> str:
    """Join natural-language prompt items cleanly."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _parse_latest_tool_result(messages: list[Any]) -> tuple[str | None, dict[str, Any]]:
    """Extract tool name and parsed JSON dict from the most recent ToolMessage."""
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            content = msg.content
            if isinstance(content, dict):
                return msg.name, content
            try:
                return msg.name, json.loads(str(content))
            except json.JSONDecodeError:
                return msg.name, {"raw": str(content)}
    return None, {}


def _append_tool_name(existing: list[str] | None, tool_name: str | None) -> list[str]:
    """Append executed tool name while preserving order."""
    updated = list(existing or [])
    if tool_name:
        updated.append(tool_name)
    return updated


def build_nodes(
    analyzer: IntentAnalyzer,
    db: BookingDatabase | None = None,
) -> dict[str, Any]:
    """Create all graph nodes bound to the provided IntentAnalyzer and SQLite database."""

    def _active_db() -> BookingDatabase:
        return db or get_database()

    def _extract_ids(config: RunnableConfig | None) -> tuple[str | None, str]:
        configurable = (config or {}).get("configurable") or {}
        thread_id = configurable.get("thread_id")
        user_id = str(configurable.get("user_id") or "default").strip() or "default"
        return (str(thread_id) if thread_id else None), user_id

    def _sync_user_profile(
        user_id: str,
        intent: str | None,
        slots: dict[str, Any],
    ) -> None:
        name = slots.get("patient_name")
        pref_location = (
            slots.get("location")
            or slots.get("clinic_location")
            or slots.get("origin")
        )
        pref_cabin = slots.get("cabin_class") if intent == "flight_booking" else None
        pref_hotel = slots.get("preference") if intent == "hotel_booking" else None
        _active_db().upsert_user(
            user_id,
            name=str(name).strip() if name else None,
            preferred_location=str(pref_location).strip() if pref_location else None,
            preferred_cabin_class=str(pref_cabin).strip() if pref_cabin else None,
            preferred_hotel_tier=str(pref_hotel).strip() if pref_hotel else None,
        )

    def _sync_thread(
        config: RunnableConfig | None,
        *,
        intent: str | None = None,
        booking_status: str | None = None,
        slots: dict[str, Any] | None = None,
        missing_slots: list[str] | None = None,
        tools_used: list[str] | None = None,
        final_response: str | None = None,
    ) -> tuple[str | None, str]:
        thread_id, user_id = _extract_ids(config)
        _sync_user_profile(user_id, intent, slots or {})
        if thread_id:
            _active_db().upsert_thread(
                thread_id,
                user_id=user_id,
                intent=intent,
                booking_status=booking_status,
                slots=slots,
                missing_slots=missing_slots,
                tools_used=tools_used,
                final_response=final_response,
            )
        return thread_id, user_id

    def understand_intent(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        prev_intent = state.get("intent")
        prev_slots = dict(state.get("slots") or {})
        analysis = analyzer.analyze(state["messages"], prev_intent, prev_slots)

        new_intent = analysis.intent
        switched_domain = (
            prev_intent in DOMAIN_REGISTRY
            and new_intent in DOMAIN_REGISTRY
            and new_intent != prev_intent
        )

        if switched_domain:
            allowed_fields = set(DOMAIN_REGISTRY[new_intent].schema.model_fields)
            merged_slots = {k: v for k, v in prev_slots.items() if k in allowed_fields}
        else:
            merged_slots = prev_slots

        allowed_new = (
            set(DOMAIN_REGISTRY[new_intent].schema.model_fields)
            if new_intent in DOMAIN_REGISTRY
            else None
        )
        for entry in analysis.extracted_slots:
            if allowed_new is None or entry.name in allowed_new:
                merged_slots[entry.name] = entry.value

        updates: dict[str, Any] = {
            "intent": new_intent,
            "intent_confidence": analysis.confidence,
            "candidate_intents": analysis.candidate_intents,
            "slots": merged_slots,
        }
        if switched_domain:
            updates["availability_info"] = None
            updates["flight_options"] = []
            updates["hotel_options"] = []
            updates["slot_attempts"] = 0

        _sync_thread(
            config,
            intent=new_intent,
            booking_status=state.get("booking_status"),
            slots=merged_slots,
            tools_used=state.get("tools_used"),
        )
        return updates

    def greet_user(state: AgentState) -> dict[str, Any]:
        greeting_msg = (
            "Hello! Nice to meet you. How can I help you today?\n"
            "I can help you book a **hotel room**, a **clinical appointment**, "
            "or a **flight**—or check the **live weather** anywhere."
        )
        user_reply = interrupt({"type": "greeting", "question": greeting_msg})
        return {
            "messages": [
                AIMessage(content=greeting_msg),
                HumanMessage(content=str(user_reply)),
            ]
        }

    def clarify_intent(state: AgentState) -> dict[str, Any]:
        raw_candidates = state.get("candidate_intents") or list(SUPPORTED_INTENTS)
        candidates = [c for c in raw_candidates if c in DOMAIN_REGISTRY] or list(
            SUPPORTED_INTENTS
        )
        option_lines = [
            f"- **{DOMAIN_REGISTRY[c].display_name}**: {DOMAIN_REGISTRY[c].description}"
            for c in candidates
        ]
        question = (
            "I can help with a few different types of bookings. "
            "Could you clarify which one you need?\n" + "\n".join(option_lines)
        )
        user_reply = interrupt(
            {
                "type": "intent_clarification",
                "question": question,
                "options": [
                    {"intent": c, "label": DOMAIN_REGISTRY[c].display_name}
                    for c in candidates
                ],
            }
        )
        return {
            "messages": [
                AIMessage(content=question),
                HumanMessage(content=str(user_reply)),
            ],
            "clarification_attempts": state.get("clarification_attempts", 0) + 1,
        }

    def extract_and_validate_slots(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        intent = state["intent"]
        spec = DOMAIN_REGISTRY[intent]
        slots = dict(state.get("slots") or {})
        missing: list[str] = []
        errors: dict[str, str] = {}

        for field_name in list(slots.keys()):
            if field_name not in spec.schema.model_fields:
                slots.pop(field_name, None)
                continue
            if slots[field_name] in (None, ""):
                slots.pop(field_name, None)

        for req in spec.required_fields:
            if req not in slots:
                missing.append(req)

        try:
            validated = spec.schema.model_validate(slots)
            if not missing:
                slots = validated.model_dump()
        except ValidationError as exc:
            for err in exc.errors():
                loc = err.get("loc", ())
                bad_field = str(loc[0]) if loc else spec.required_fields[-1]
                if err.get("type") == "missing":
                    if bad_field not in missing:
                        missing.append(bad_field)
                    continue
                errors[bad_field] = err.get("msg", "Invalid value")
                slots.pop(bad_field, None)
                if bad_field not in missing:
                    missing.append(bad_field)

        if errors:
            missing_set = set(missing)
            ordered_req = list(spec.required_fields)
            missing = (
                [f for f in ordered_req if f in errors]
                + [f for f in missing if f in errors and f not in ordered_req]
                + [f for f in ordered_req if f in missing_set and f not in errors]
                + [f for f in missing if f not in errors and f not in ordered_req]
            )

        _sync_thread(
            config,
            intent=intent,
            booking_status=state.get("booking_status"),
            slots=slots,
            missing_slots=missing,
            tools_used=state.get("tools_used"),
        )
        return {
            "slots": slots,
            "missing_slots": missing,
            "slot_errors": errors,
        }

    def ask_for_slots(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        spec = DOMAIN_REGISTRY[intent]
        missing = list(state.get("missing_slots") or [])
        errors = state.get("slot_errors") or {}

        tap_controls: list[dict[str, Any]] = []
        current_slots = dict(state.get("slots") or {})
        if intent == "flight_booking" and "origin" not in missing and "destination" not in missing:
            tap_missing = [f for f in missing if f in FLIGHT_TAP_FIELDS]
            batch = tap_missing or missing[:2]
            tap_controls = _build_tap_controls(intent, batch, current_slots)
        elif intent == "hotel_booking" and "location" not in missing:
            tap_missing = [f for f in missing if f in HOTEL_TAP_FIELDS]
            batch = tap_missing or missing[:2]
            tap_controls = _build_tap_controls(intent, batch, current_slots)
        else:
            batch = missing[:2]

        prompts = [spec.field_prompts.get(f, f.replace("_", " ")) for f in batch]
        error_notes = [
            f"Note on {spec.field_prompts.get(f, f)}: {errors[f]}."
            for f in batch
            if f in errors
        ]
        prefix = (" ".join(error_notes) + " ") if error_notes else ""
        if tap_controls:
            question = (
                f"{prefix}Select your **{spec.display_name}** preferences below "
                f"({_format_slot_list(prompts)}):"
            )
        else:
            question = (
                f"{prefix}To continue with your **{spec.display_name}** request, "
                f"please share the {_format_slot_list(prompts)}."
            )

        payload: dict[str, Any] = {
            "type": "slot_filling",
            "intent": intent,
            "missing_slots": batch,
            "question": question,
        }
        if tap_controls:
            payload["tap_controls"] = tap_controls

        user_reply = interrupt(payload)
        return {
            "messages": [
                AIMessage(content=question),
                HumanMessage(content=str(user_reply)),
            ],
            "slot_attempts": state.get("slot_attempts", 0) + 1,
        }

    def prepare_utility_call(state: AgentState) -> dict[str, Any]:
        tool_call_msg = analyzer.plan_utility_call(state["intent"], state["slots"])
        return {"messages": [tool_call_msg]}

    def finalize_weather(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        tool_name, result = _parse_latest_tool_result(state["messages"])
        summary = result.get("summary") or "Weather check completed."
        tools_used = _append_tool_name(state.get("tools_used"), tool_name)
        slots = dict(state.get("slots") or {})
        thread_id, user_id = _sync_thread(
            config,
            intent=state.get("intent"),
            booking_status="completed",
            slots=slots,
            missing_slots=[],
            tools_used=tools_used,
            final_response=summary,
        )
        _active_db().save_search_history(
            domain="weather",
            query=slots,
            result_summary=summary,
            result=result,
            thread_id=thread_id,
            user_id=user_id,
        )
        return {
            "booking_status": "completed",
            "booking_result": result,
            "tools_used": tools_used,
            "final_response": summary,
            "messages": [AIMessage(content=summary)],
        }

    def prepare_availability_check(state: AgentState) -> dict[str, Any]:
        tool_call_msg = analyzer.plan_availability_check(
            state["intent"], state["slots"]
        )
        return {"messages": [tool_call_msg]}

    def process_availability(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        tool_name, availability = _parse_latest_tool_result(state["messages"])
        flights = availability.get("flights") or []
        hotels = availability.get("hotels") or []
        tools_used = _append_tool_name(state.get("tools_used"), tool_name)
        slots = dict(state.get("slots") or {})
        thread_id, user_id = _sync_thread(
            config,
            intent=state.get("intent"),
            booking_status=state.get("booking_status"),
            slots=slots,
            missing_slots=[],
            tools_used=tools_used,
        )
        _active_db().save_search_history(
            domain=str(state.get("intent") or tool_name or "search"),
            query=slots,
            result_summary=str(availability.get("note") or f"Executed {tool_name}"),
            result=availability,
            thread_id=thread_id,
            user_id=user_id,
        )
        return {
            "availability_info": availability,
            "flight_options": flights,
            "hotel_options": hotels,
            "tools_used": tools_used,
        }

    def finalize_flight_search(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        flights = state.get("flight_options") or []
        slots = dict(state.get("slots") or {})
        availability = state.get("availability_info") or {}
        origin_label = availability.get("origin") or slots.get("origin")
        dest_label = availability.get("destination") or slots.get("destination")
        airport_note = availability.get("airport_note")
        note_prefix = f"{airport_note}\n" if airport_note else ""
        summary = (
            f"{note_prefix}Prepared **{len(flights)} {slots.get('cabin_class', 'Economy')}** flight options from "
            f"**{origin_label}** to **{dest_label}** on "
            f"**{slots.get('departure_date')}** (sorted by **{slots.get('preference', 'Cheapest')}**). "
            "Fares shown are estimates—click any flight card below to view live availability and book on that provider's site."
        )
        _sync_thread(
            config,
            intent=state.get("intent"),
            booking_status="completed",
            slots=slots,
            missing_slots=[],
            tools_used=state.get("tools_used"),
            final_response=summary,
        )
        return {
            "booking_status": "completed",
            "booking_result": {
                "domain": "Flight Search",
                "status": "links_ready",
                "summary": summary,
                "flights": flights,
                "web_sources": availability.get("web_sources") or [],
            },
            "final_response": summary,
            "messages": [AIMessage(content=summary)],
        }

    def select_option(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        availability = state.get("availability_info") or {}
        web_sources = availability.get("web_sources") or []
        slots = dict(state.get("slots") or {})

        if intent == "hotel_booking":
            options = state.get("hotel_options") or []
            question = (
                f"I searched the web and found **{len(options)}** hotels in **{slots.get('location')}** "
                f"(sorted by **{slots.get('preference', 'Popular')}**). "
                "Tap a hotel below to select it, or open a link to view details:"
            )
            payload: dict[str, Any] = {
                "type": "hotel_selection",
                "intent": "hotel_booking",
                "question": question,
                "hotels": options,
                "web_sources": web_sources,
            }
            id_key, slot_key, status = "hotel_id", "selected_hotel", "selecting_hotel"
        else:
            options = state.get("flight_options") or []
            question = (
                f"I searched the web and found **{len(options)} {slots.get('cabin_class', 'Economy')}** "
                f"flight options from **{slots.get('origin')}** to **{slots.get('destination')}** "
                f"on **{slots.get('departure_date')}** (sorted by **{slots.get('preference', 'Cheapest')}**). "
                "Tap a flight below to select it:"
            )
            payload = {
                "type": "flight_selection",
                "intent": "flight_booking",
                "question": question,
                "flights": options,
                "web_sources": web_sources,
            }
            id_key, slot_key, status = "flight_id", "selected_flight", "selecting_flight"

        reply = interrupt(payload)
        reply_str = str(reply).strip()
        lower_reply = reply_str.lower()

        matched: dict[str, Any] | None = None
        for opt in options:
            if opt[id_key].lower() in lower_reply or opt["label"].lower() == lower_reply:
                matched = opt
                break
            opt_name = (opt.get("name") or opt.get("airline") or "").lower()
            if opt_name and opt_name in lower_reply:
                matched = opt
                break
        if matched is None and lower_reply.isdigit():
            idx = int(lower_reply) - 1
            if 0 <= idx < len(options):
                matched = options[idx]
        if matched is None:
            for opt in options:
                tag = (opt.get("tag") or "").lower()
                if tag and tag in lower_reply:
                    matched = opt
                    break

        if matched is not None:
            slots[slot_key] = matched["label"]
            return {
                "slots": slots,
                "booking_status": status,
                "messages": [
                    AIMessage(content=question),
                    HumanMessage(content=reply_str),
                ],
            }

        if lower_reply in {"cancel", "stop", "never mind", "nevermind", "abort", "quit", "no", "no thanks"}:
            return {
                "booking_status": "cancelled",
                "messages": [
                    AIMessage(content=question),
                    HumanMessage(content=reply_str),
                ],
            }

        slots.pop(slot_key, None)
        return {
            "slots": slots,
            "booking_status": "collecting",
            "availability_info": None,
            "flight_options": [],
            "hotel_options": [],
            "messages": [
                AIMessage(content=question),
                HumanMessage(content=reply_str),
            ],
        }

    def confirm_booking(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        slots = dict(state.get("slots") or {})
        availability = state.get("availability_info") or {}
        summary = _format_booking_summary(intent, slots, availability)
        reply = interrupt(
            {
                "type": "confirmation",
                "intent": intent,
                "slots": slots,
                "availability_info": availability or None,
                "clinical_options": availability.get("clinical_options") or [],
                "web_sources": availability.get("web_sources") or [],
                "question": summary,
            }
        )
        return {
            "confirmation_reply": str(reply),
            "booking_status": "awaiting_confirmation",
            "messages": [
                AIMessage(content=summary),
                HumanMessage(content=str(reply)),
            ],
        }

    def parse_confirmation(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        slots = dict(state.get("slots") or {})
        summary = _format_booking_summary(
            intent, slots, state.get("availability_info")
        )
        reply = state.get("confirmation_reply") or ""
        decision = analyzer.parse_confirmation(reply, summary)

        if decision.action == "confirm":
            return {"booking_status": "confirmed"}
        if decision.action == "cancel":
            return {"booking_status": "cancelled"}

        if intent == "flight_booking":
            slots.pop("selected_flight", None)
        elif intent == "hotel_booking":
            slots.pop("selected_hotel", None)
        return {
            "booking_status": "collecting",
            "slots": slots,
            "availability_info": None,
            "flight_options": [],
            "hotel_options": [],
        }

    def prepare_booking_call(state: AgentState) -> dict[str, Any]:
        tool_call_msg = analyzer.plan_booking_call(state["intent"], state["slots"])
        return {"messages": [tool_call_msg]}

    def finalize_booking(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        tool_name, result = _parse_latest_tool_result(state["messages"])
        availability = state.get("availability_info") or {}
        if availability.get("clinical_options"):
            result = {
                **result,
                "clinical_options": availability["clinical_options"],
                "web_sources": availability.get("web_sources") or [],
            }
        summary = result.get("summary") or "Booking confirmed."
        tools_used = _append_tool_name(state.get("tools_used"), tool_name)
        slots = dict(state.get("slots") or {})
        thread_id, user_id = _sync_thread(
            config,
            intent=state.get("intent"),
            booking_status="completed",
            slots=slots,
            missing_slots=[],
            tools_used=tools_used,
            final_response=summary,
        )
        if confirmation_id := result.get("confirmation_id"):
            _active_db().save_booking(
                confirmation_id=str(confirmation_id),
                domain=str(result.get("domain") or state.get("intent") or "Booking"),
                status=str(result.get("status") or "confirmed"),
                details=result.get("details") or slots,
                summary=summary,
                intent=state.get("intent"),
                thread_id=thread_id,
                user_id=user_id,
            )
        return {
            "booking_status": "completed",
            "booking_result": result,
            "tools_used": tools_used,
            "final_response": summary,
            "messages": [AIMessage(content=summary)],
        }

    def cancel_booking(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        msg = "No problem—your booking request has been cancelled."
        _sync_thread(
            config,
            intent=state.get("intent"),
            booking_status="cancelled",
            slots=state.get("slots") or {},
            missing_slots=state.get("missing_slots") or [],
            tools_used=state.get("tools_used"),
            final_response=msg,
        )
        return {
            "booking_status": "cancelled",
            "final_response": msg,
            "messages": [AIMessage(content=msg)],
        }

    def fallback_response(
        state: AgentState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        if state.get("intent") == "out_of_scope":
            msg = (
                "I specialize in booking **hotel rooms**, **clinical appointments**, "
                "and **flights**—as well as checking **live weather**. "
                "Let me know if you'd like help with any of those!"
            )
        elif state.get("slot_attempts", 0) >= MAX_SLOT_ATTEMPTS:
            msg = (
                "I'm having trouble collecting all the required details. "
                "Please start a fresh conversation when you're ready to try again."
            )
        else:
            msg = (
                "I'm still unsure which type of booking you need. "
                "Please start over and specify whether you'd like a hotel room, "
                "clinical appointment, or flight."
            )
        _sync_thread(
            config,
            intent=state.get("intent"),
            booking_status="cancelled",
            slots=state.get("slots") or {},
            missing_slots=state.get("missing_slots") or [],
            tools_used=state.get("tools_used"),
            final_response=msg,
        )
        return {
            "booking_status": "cancelled",
            "final_response": msg,
            "messages": [AIMessage(content=msg)],
        }

    return {
        "understand_intent": understand_intent,
        "greet_user": greet_user,
        "clarify_intent": clarify_intent,
        "extract_and_validate_slots": extract_and_validate_slots,
        "ask_for_slots": ask_for_slots,
        "prepare_utility_call": prepare_utility_call,
        "finalize_weather": finalize_weather,
        "prepare_availability_check": prepare_availability_check,
        "process_availability": process_availability,
        "finalize_flight_search": finalize_flight_search,
        "select_option": select_option,
        "confirm_booking": confirm_booking,
        "parse_confirmation": parse_confirmation,
        "prepare_booking_call": prepare_booking_call,
        "finalize_booking": finalize_booking,
        "cancel_booking": cancel_booking,
        "fallback_response": fallback_response,
    }


def route_after_intent(state: AgentState) -> str:
    """Route based on intent clarity and confidence."""
    intent = state.get("intent")
    confidence = state.get("intent_confidence", 0.0)
    attempts = state.get("clarification_attempts", 0)

    if intent == "greeting":
        return "greet_user"

    if intent == "cancel":
        return "cancel_booking"

    if intent == "out_of_scope":
        return "fallback_response"

    if intent not in DOMAIN_REGISTRY or intent == "ambiguous" or confidence < CONFIDENCE_THRESHOLD:
        if attempts >= MAX_CLARIFICATION_ATTEMPTS:
            return "fallback_response"
        return "clarify_intent"

    return "extract_and_validate_slots"


def route_after_slots(state: AgentState) -> str:
    """Route to slot prompt, weather utility tool, or booking availability tool."""
    if state.get("missing_slots"):
        if state.get("slot_attempts", 0) >= MAX_SLOT_ATTEMPTS:
            return "fallback_response"
        return "ask_for_slots"
    if state.get("intent") == "weather":
        return "prepare_utility_call"
    return "prepare_availability_check"


def route_after_availability(state: AgentState) -> str:
    """Route flight searches to direct redirect links, and hotels to interactive selection."""
    intent = state.get("intent")
    slots = state.get("slots") or {}
    if intent == "flight_booking":
        return "finalize_flight_search"
    if intent == "hotel_booking" and state.get("hotel_options") and not slots.get("selected_hotel"):
        return "select_option"
    return "confirm_booking"


def route_after_selection(state: AgentState) -> str:
    """Route after option selection: proceed to confirmation, cancel, or re-analyze."""
    status = state.get("booking_status")
    if status == "cancelled":
        return "cancel_booking"
    if status in {"selecting_hotel", "selecting_flight"}:
        return "confirm_booking"
    return "understand_intent"


def route_after_confirm(state: AgentState) -> str:
    """Route based on parsed confirmation decision."""
    status = state.get("booking_status")
    if status == "confirmed":
        return "prepare_booking_call"
    if status == "cancelled":
        return "cancel_booking"
    return "understand_intent"

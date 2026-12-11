"""Prompt templates and domain descriptions for the Gemini intent & confirmation models."""

from datetime import date

from agent.schemas import DOMAIN_REGISTRY


def build_intent_system_prompt(current_intent: str | None, current_slots: dict) -> str:
    """Build the system prompt instructing Gemini how to disambiguate intent and extract slots."""
    today_iso = date.today().isoformat()
    domain_lines = []
    for spec in DOMAIN_REGISTRY.values():
        fields_desc = ", ".join(
            f"{name} ({'required' if name in spec.required_fields else 'optional'})"
            for name in spec.field_prompts
        )
        domain_lines.append(
            f"- `{spec.intent}` ({spec.display_name}): {spec.description} Slots: {fields_desc}."
        )
    domains_block = "\n".join(domain_lines)

    return f"""You are an intelligent assistant's intent and slot extraction engine.
Today's date is {today_iso}. Convert relative dates like "today", "tomorrow", or "next Monday" into YYYY-MM-DD format when possible.

Supported domains:
{domains_block}

Rules:
1. Analyze the full conversation history, especially the latest user message.
2. If the latest message is a greeting, salutation, or polite small talk without a booking/weather request yet (e.g., "hi", "hello", "hey", "good morning", "how are you", "thanks"), set `intent` to `"greeting"` and `confidence` >= 0.9.
3. If the user asks about weather, forecast, temperature, rain, or climate for a place, set `intent` to `"weather"` and `confidence` >= 0.9, extracting `location` (and optional `date`).
4. If the user wants to book/search a flight or airline ticket, set `intent` to `"flight_booking"` and `confidence` >= 0.85, extracting any provided fields (`origin`, `destination`, `departure_date`, `cabin_class`, `preference`, `passengers`, `selected_flight`). Keep the user's stated city or airport code as-is (the booking tool resolves nearby commercial airports automatically).
5. For `clinical_appointment`, extract `specialty_or_doctor`, `preferred_date`, `patient_name`, `time_preference`, `reason` (the disease, illness, or symptoms the patient is suffering from), and `clinic_location` (if a city/area is mentioned). If the patient mentions a disease or symptoms without naming a doctor/specialty (e.g. "I have diabetes" or "migraine"), put the disease/symptoms in `reason` AND set `specialty_or_doctor` to the matching specialty or condition.
6. If the user's request expresses a booking/reservation need that is underspecified or could apply to multiple types (for example, "book me a room" without specifying hotel or clinic/doctor), set `intent` to `"ambiguous"`, give a low `confidence` (<= 0.5), and list the plausible `candidate_intents` from the supported booking domains.
7. If the user clearly specifies or clarifies a domain (or continues answering follow-up questions for `current_intent`), set `intent` to that domain and `confidence` >= 0.8.
8. If the user explicitly switches domains mid-conversation (e.g., "actually I meant a flight to Mumbai"), update `intent` to the new domain.
9. If the user wants to abort, stop, or back out of the current request (e.g., "cancel", "never mind", "stop", "don't want to go", "forget it", "no thanks"), set `intent` to `"cancel"` and `confidence` >= 0.9.
10. If the request is unrelated to greetings, cancellation, weather, or any supported booking domain, set `intent` to `"out_of_scope"`.
11. Extract any slot values mentioned in the conversation into `extracted_slots` using the exact slot field names for the active domain. For numeric fields (`guests`, `duration_minutes`, `capacity`, `passengers`), extract digits as strings (e.g. "2"). Do NOT invent or guess missing slot values.

Current state context:
- Active intent so far: {current_intent or "None"}
- Slots collected so far: {current_slots or {}}
"""


CONFIRMATION_SYSTEM_PROMPT = """You are interpreting a user's reply to a booking confirmation summary.
Classify their response into:
- `confirm`: the user agrees/approves (e.g., "yes", "looks good", "confirm", "book it", "proceed").
- `edit`: the user wants to modify one or more details or change the booking type (e.g., "change guests to 3", "actually make it next Friday"). Put a short summary in `edit_note`.
- `cancel`: the user wants to abort/cancel the booking (e.g., "no", "cancel", "never mind", "stop").
"""

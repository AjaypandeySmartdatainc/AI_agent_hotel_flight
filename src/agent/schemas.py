"""Pydantic schemas for intent analysis, slot validation, and domain registry."""

from dataclasses import dataclass
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from agent.state import IntentType

SUPPORTED_INTENTS: tuple[str, ...] = (
    "hotel_booking",
    "clinical_appointment",
    "meeting_room",
    "flight_booking",
)


def _coerce_positive_int(value: object) -> object:
    """Extract numeric digits from strings like '2 guests' or '60 minutes'."""
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        if digits:
            return int(digits)
    return value


class SlotEntry(BaseModel):
    """Flat key-value slot pair compatible with Gemini structured JSON schemas."""

    name: str = Field(description="Exact slot field name for the active domain.")
    value: str = Field(description="Extracted value as a clean string.")


class IntentAnalysis(BaseModel):
    """Structured LLM output for intent classification and slot extraction."""

    intent: IntentType = Field(
        description=(
            "Classified user intent: greeting, hotel_booking, clinical_appointment, "
            "meeting_room, flight_booking, weather, ambiguous (when multiple booking "
            "types fit, e.g. 'book a room'), or out_of_scope."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 to 1.0.",
    )
    candidate_intents: list[str] = Field(
        default_factory=list,
        description=(
            "Plausible domain intents when intent is ambiguous or confidence is low, "
            "e.g. ['hotel_booking', 'clinical_appointment', 'meeting_room']."
        ),
    )
    extracted_slots: list[SlotEntry] = Field(
        default_factory=list,
        description="Any slot values explicitly provided or updated by the user.",
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why this intent and these slots were chosen.",
    )


class ConfirmationDecision(BaseModel):
    """Structured interpretation of the user's response to a booking confirmation prompt."""

    action: Literal["confirm", "edit", "cancel"] = Field(
        description="Whether the user approved, wants to change details, or cancelled."
    )
    edit_note: Optional[str] = Field(
        default=None,
        description="Summary of requested edits if action is 'edit'.",
    )


class HotelBookingSlots(BaseModel):
    """Required and optional details for booking a hotel room."""

    location: str = Field(min_length=2, description="City or hotel area.")
    check_in_date: str = Field(min_length=4, description="Check-in date (YYYY-MM-DD).")
    check_out_date: str = Field(min_length=4, description="Check-out date (YYYY-MM-DD).")
    guests: int = Field(ge=1, le=20, description="Number of guests.")
    preference: str = Field(
        default="Popular",
        description="Hotel price/style preference: Low Price, Popular, Mid-Range, or High Price.",
    )
    room_type: Optional[str] = Field(
        default="standard",
        description="Room preference (standard, deluxe, suite).",
    )
    selected_hotel: Optional[str] = Field(
        default=None,
        description="Selected hotel option chosen from search results.",
    )

    @field_validator("guests", mode="before")
    @classmethod
    def _parse_guests(cls, value: object) -> object:
        return _coerce_positive_int(value)

    @field_validator("check_out_date")
    @classmethod
    def _check_date_order(cls, value: str, info: ValidationInfo) -> str:
        check_in_raw = info.data.get("check_in_date")
        if not check_in_raw:
            return value
        try:
            check_in = date.fromisoformat(str(check_in_raw))
            check_out = date.fromisoformat(value)
        except ValueError:
            return value
        if check_out <= check_in:
            raise ValueError("check-out date must be after check-in date")
        return value


class ClinicalAppointmentSlots(BaseModel):
    """Required and optional details for booking a clinical/medical appointment."""

    specialty_or_doctor: str = Field(min_length=2, description="Medical specialty or doctor name.")
    preferred_date: str = Field(min_length=4, description="Appointment date (YYYY-MM-DD).")
    patient_name: str = Field(min_length=2, description="Full name of the patient.")
    time_preference: Optional[str] = Field(
        default="any available",
        description="Morning, afternoon, or specific time.",
    )
    reason: Optional[str] = Field(default=None, description="Optional symptoms or visit reason.")


class MeetingRoomSlots(BaseModel):
    """Required and optional details for reserving a meeting or conference room."""

    date: str = Field(min_length=4, description="Meeting date (YYYY-MM-DD).")
    start_time: str = Field(min_length=2, description="Start time (e.g. 14:00 or 2:00 PM).")
    duration_minutes: int = Field(ge=15, le=480, description="Duration in minutes.")
    capacity: int = Field(ge=1, le=200, description="Number of attendees.")
    av_equipment: Optional[str] = Field(
        default="standard display",
        description="Optional AV/projector needs.",
    )

    @field_validator("duration_minutes", "capacity", mode="before")
    @classmethod
    def _parse_ints(cls, value: object) -> object:
        return _coerce_positive_int(value)


class FlightBookingSlots(BaseModel):
    """Required and optional details for searching and booking a flight."""

    origin: str = Field(min_length=2, description="Departure city or airport code.")
    destination: str = Field(min_length=2, description="Arrival city or airport code.")
    departure_date: str = Field(min_length=4, description="Departure date (YYYY-MM-DD).")
    cabin_class: str = Field(
        default="Economy",
        description="Cabin class: Economy, Premium Economy, Business, or First.",
    )
    preference: str = Field(
        default="Cheapest",
        description="Flight priority: Cheapest, Popular, Fastest, or Direct.",
    )
    passengers: int = Field(ge=1, le=9, description="Number of passengers.")
    selected_flight: Optional[str] = Field(
        default=None,
        description="Selected flight identifier/summary chosen from search results.",
    )

    @field_validator("passengers", mode="before")
    @classmethod
    def _parse_passengers(cls, value: object) -> object:
        return _coerce_positive_int(value)


class WeatherSlots(BaseModel):
    """Parameters for weather lookup tool."""

    location: str = Field(min_length=2, description="City or location name.")
    date: Optional[str] = Field(default=None, description="Optional date (YYYY-MM-DD).")


@dataclass(frozen=True)
class DomainSpec:
    """Configuration describing a supported booking or tool domain."""

    intent: str
    display_name: str
    description: str
    schema: type[BaseModel]
    required_fields: tuple[str, ...]
    field_prompts: dict[str, str]


DOMAIN_REGISTRY: dict[str, DomainSpec] = {
    "hotel_booking": DomainSpec(
        intent="hotel_booking",
        display_name="Hotel Room",
        description="Overnight stays, resorts, guest rooms, and check-in/check-out bookings.",
        schema=HotelBookingSlots,
        required_fields=("location", "check_in_date", "check_out_date", "guests", "preference"),
        field_prompts={
            "location": "city or destination",
            "check_in_date": "check-in date",
            "check_out_date": "check-out date",
            "guests": "number of guests",
            "preference": "hotel price tier (Low Price, Popular, Mid-Range, High Price)",
            "room_type": "preferred room type (standard, deluxe, suite)",
            "selected_hotel": "selected hotel",
        },
    ),
    "clinical_appointment": DomainSpec(
        intent="clinical_appointment",
        display_name="Clinical Appointment",
        description="Doctor consultations, clinic visits, checkups, and medical exam rooms.",
        schema=ClinicalAppointmentSlots,
        required_fields=("specialty_or_doctor", "preferred_date", "patient_name"),
        field_prompts={
            "specialty_or_doctor": "medical specialty or doctor name",
            "preferred_date": "preferred appointment date",
            "patient_name": "patient's full name",
            "time_preference": "preferred time of day",
            "reason": "reason for the visit",
        },
    ),
    "meeting_room": DomainSpec(
        intent="meeting_room",
        display_name="Meeting Room",
        description="Conference rooms, office workspaces, or team meeting reservations.",
        schema=MeetingRoomSlots,
        required_fields=("date", "start_time", "duration_minutes", "capacity"),
        field_prompts={
            "date": "meeting date",
            "start_time": "start time",
            "duration_minutes": "duration (in minutes)",
            "capacity": "number of attendees",
            "av_equipment": "any AV/projector requirements",
        },
    ),
    "flight_booking": DomainSpec(
        intent="flight_booking",
        display_name="Flight Booking",
        description="Search flights online by class (Economy/Business), date, and Cheapest/Popular options.",
        schema=FlightBookingSlots,
        required_fields=(
            "origin",
            "destination",
            "departure_date",
            "cabin_class",
            "preference",
            "passengers",
        ),
        field_prompts={
            "origin": "departure city or airport",
            "destination": "destination city or airport",
            "departure_date": "departure date",
            "cabin_class": "flight class (Economy, Premium Economy, Business, First)",
            "preference": "flight preference (Cheapest, Popular, Fastest, Direct)",
            "passengers": "number of passengers",
            "selected_flight": "selected flight option",
        },
    ),
    "weather": DomainSpec(
        intent="weather",
        display_name="Weather Check",
        description="Live weather forecast and current conditions for a city.",
        schema=WeatherSlots,
        required_fields=("location",),
        field_prompts={
            "location": "city or location",
            "date": "date",
        },
    ),
}

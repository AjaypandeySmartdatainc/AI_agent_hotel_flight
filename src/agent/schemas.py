"""Pydantic schemas for intent analysis, slot validation, and domain registry."""

import re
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

# Maps normalized city names to (Airport City, IATA Code, optional nearby-airport note)
CITY_AIRPORT_MAP: dict[str, tuple[str, str, str | None]] = {
    "delhi": ("Delhi", "DEL", None),
    "new delhi": ("Delhi", "DEL", None),
    "mumbai": ("Mumbai", "BOM", None),
    "bombay": ("Mumbai", "BOM", None),
    "bengaluru": ("Bengaluru", "BLR", None),
    "bangalore": ("Bengaluru", "BLR", None),
    "chandigarh": ("Chandigarh", "IXC", None),
    "hyderabad": ("Hyderabad", "HYD", None),
    "chennai": ("Chennai", "MAA", None),
    "kolkata": ("Kolkata", "CCU", None),
    "goa": ("Goa", "GOI", None),
    "pune": ("Pune", "PNQ", None),
    "jaipur": ("Jaipur", "JAI", None),
    "ahmedabad": ("Ahmedabad", "AMD", None),
    "kochi": ("Kochi", "COK", None),
    "cochin": ("Kochi", "COK", None),
    "lucknow": ("Lucknow", "LKO", None),
    "amritsar": ("Amritsar", "ATQ", None),
    "srinagar": ("Srinagar", "SXR", None),
    "raipur": ("Raipur", "RPR", None),
    "patna": ("Patna", "PAT", None),
    "bhubaneswar": ("Bhubaneswar", "BBI", None),
    "guwahati": ("Guwahati", "GAU", None),
    "indore": ("Indore", "IDR", None),
    "varanasi": ("Varanasi", "VNS", None),
    "london": ("London", "LHR", None),
    "new york": ("New York", "JFK", None),
    "san francisco": ("San Francisco", "SFO", None),
    "los angeles": ("Los Angeles", "LAX", None),
    "dubai": ("Dubai", "DXB", None),
    "singapore": ("Singapore", "SIN", None),
    "bangkok": ("Bangkok", "BKK", None),
    "tokyo": ("Tokyo", "TYO", None),
    "paris": ("Paris", "CDG", None),
    "toronto": ("Toronto", "YYZ", None),
    # Non-airport / satellite cities mapped to nearest commercial airport
    "zirakpur": ("Chandigarh", "IXC", "Zirakpur has no airport; using nearest airport Chandigarh (IXC)."),
    "mohali": ("Chandigarh", "IXC", "Mohali is served by Chandigarh International Airport (IXC)."),
    "panchkula": ("Chandigarh", "IXC", "Panchkula has no airport; using nearest airport Chandigarh (IXC)."),
    "kharar": ("Chandigarh", "IXC", "Kharar has no airport; using nearest airport Chandigarh (IXC)."),
    "dera bassi": ("Chandigarh", "IXC", "Dera Bassi has no airport; using nearest airport Chandigarh (IXC)."),
    "derabassi": ("Chandigarh", "IXC", "Dera Bassi has no airport; using nearest airport Chandigarh (IXC)."),
    "noida": ("Delhi", "DEL", "Noida has no commercial airport; using nearest airport Delhi (DEL)."),
    "greater noida": ("Delhi", "DEL", "Greater Noida is served by Delhi Airport (DEL)."),
    "gurgaon": ("Delhi", "DEL", "Gurgaon is served by Delhi Airport (DEL)."),
    "gurugram": ("Delhi", "DEL", "Gurugram is served by Delhi Airport (DEL)."),
    "faridabad": ("Delhi", "DEL", "Faridabad is served by Delhi Airport (DEL)."),
    "ghaziabad": ("Delhi", "DEL", "Ghaziabad is served by Delhi Airport (DEL)."),
    "navi mumbai": ("Mumbai", "BOM", "Navi Mumbai is served by Mumbai Airport (BOM)."),
    "thane": ("Mumbai", "BOM", "Thane is served by Mumbai Airport (BOM)."),
    "howrah": ("Kolkata", "CCU", "Howrah is served by Kolkata Airport (CCU)."),
    "secunderabad": ("Hyderabad", "HYD", "Secunderabad is served by Hyderabad Airport (HYD)."),
}

IATA_CITY_MAP: dict[str, str] = {
    iata: city for city, iata, note in CITY_AIRPORT_MAP.values() if note is None
}


def resolve_airport_location(raw_location: str) -> dict[str, str | None]:
    """Resolve a city or IATA code to its airport city, IATA code, and optional nearby note."""
    cleaned = raw_location.strip()
    paren_match = re.search(r"\(([A-Za-z]{3})\)", cleaned)
    if paren_match:
        iata = paren_match.group(1).upper()
        city_part = re.sub(r"\s*\([A-Za-z]{3}\)\s*", "", cleaned).strip()
        city = city_part or IATA_CITY_MAP.get(iata, iata)
        return {"raw": cleaned, "city": city, "iata": iata, "note": None}

    if len(cleaned) == 3 and cleaned.isalpha():
        iata = cleaned.upper()
        city = IATA_CITY_MAP.get(iata, iata)
        return {"raw": cleaned, "city": city, "iata": iata, "note": None}

    normalized = re.sub(r"\s+", " ", cleaned.lower().split(",")[0].strip())
    if normalized in CITY_AIRPORT_MAP:
        city, iata, note = CITY_AIRPORT_MAP[normalized]
        return {"raw": cleaned, "city": city, "iata": iata, "note": note}

    return {"raw": cleaned, "city": cleaned, "iata": None, "note": None}


def _validate_iso_date(value: str, *, allow_past: bool = False) -> str:
    """Validate YYYY-MM-DD format and optionally reject past dates."""
    cleaned = value.strip()
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError("date must be a valid YYYY-MM-DD calendar date") from exc
    if not allow_past and parsed < date.today():
        raise ValueError("date cannot be in the past")
    return cleaned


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

    @field_validator("check_in_date", "check_out_date")
    @classmethod
    def _validate_dates(cls, value: str) -> str:
        return _validate_iso_date(value)

    @field_validator("check_out_date")
    @classmethod
    def _check_date_order(cls, value: str, info: ValidationInfo) -> str:
        check_in_raw = info.data.get("check_in_date")
        if not check_in_raw:
            return value
        check_in = date.fromisoformat(str(check_in_raw))
        check_out = date.fromisoformat(value)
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

    @field_validator("preferred_date")
    @classmethod
    def _validate_preferred_date(cls, value: str) -> str:
        return _validate_iso_date(value)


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

    @field_validator("date")
    @classmethod
    def _validate_meeting_date(cls, value: str) -> str:
        return _validate_iso_date(value)

    @field_validator("start_time")
    @classmethod
    def _validate_start_time(cls, value: str) -> str:
        cleaned = value.strip()
        if not any(ch.isdigit() for ch in cleaned):
            raise ValueError("start time must include a valid time (e.g. 14:00 or 2:00 PM)")
        return cleaned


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

    @field_validator("departure_date")
    @classmethod
    def _validate_departure_date(cls, value: str) -> str:
        return _validate_iso_date(value)

    @field_validator("destination")
    @classmethod
    def _check_distinct_route(cls, value: str, info: ValidationInfo) -> str:
        origin_raw = info.data.get("origin")
        if not origin_raw:
            return value
        orig_info = resolve_airport_location(str(origin_raw))
        dest_info = resolve_airport_location(value)
        same_iata = orig_info["iata"] and dest_info["iata"] and orig_info["iata"] == dest_info["iata"]
        same_city = (orig_info["city"] or "").lower() == (dest_info["city"] or "").lower()
        if same_iata or same_city:
            airport_label = (
                f"{dest_info['city']} ({dest_info['iata']})"
                if dest_info["iata"]
                else (dest_info["city"] or value)
            )
            raise ValueError(
                f"destination resolves to the same airport/city as origin ({airport_label}); "
                "please choose a different destination"
            )
        return value


class WeatherSlots(BaseModel):
    """Parameters for weather lookup tool."""

    location: str = Field(min_length=2, description="City or location name.")
    date: Optional[str] = Field(default=None, description="Optional date (YYYY-MM-DD).")

    @field_validator("date")
    @classmethod
    def _validate_weather_date(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _validate_iso_date(value, allow_past=True)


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

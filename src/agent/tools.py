"""LangChain @tool definitions for availability checks, web flight search, weather, and booking."""

from typing import Optional

from langchain_core.tools import tool

from agent.services import (
    book_clinical_appointment,
    book_flight,
    book_hotel_room,
    book_meeting_room,
    fetch_weather,
    search_web_flights,
    search_web_hotels,
)


@tool
def check_hotel_availability(
    location: str,
    check_in_date: str,
    check_out_date: str,
    guests: int,
    preference: str = "Popular",
) -> dict:
    """Search the web for hotels and return ranked options with prices and booking links."""
    return search_web_hotels(
        location=location,
        check_in_date=check_in_date,
        check_out_date=check_out_date,
        guests=guests,
        preference=preference,
    )


@tool
def find_clinical_slots(
    specialty_or_doctor: str,
    preferred_date: str,
) -> dict:
    """Find open clinical appointment time slots for a doctor or medical specialty."""
    return {
        "available": True,
        "specialty_or_doctor": specialty_or_doctor,
        "preferred_date": preferred_date,
        "open_slots": ["09:30 AM", "11:15 AM", "03:00 PM"],
        "clinic_wing": "Outpatient Building B, Floor 2",
        "note": f"Open slots found with {specialty_or_doctor} on {preferred_date}.",
    }


@tool
def check_meeting_room_availability(
    date: str,
    start_time: str,
    duration_minutes: int,
    capacity: int,
) -> dict:
    """Check conference or meeting room availability for the requested time and capacity."""
    room_name = "Boardroom Alpha" if capacity > 10 else "Focus Room 4B"
    return {
        "available": True,
        "room_name": room_name,
        "date": date,
        "start_time": start_time,
        "duration_minutes": duration_minutes,
        "capacity": capacity,
        "equipment": ["4K Display", "Video Conferencing", "Whiteboard"],
        "note": f"{room_name} is available on {date} at {start_time}.",
    }


@tool
def search_flights_tool(
    origin: str,
    destination: str,
    departure_date: str,
    cabin_class: str = "Economy",
    preference: str = "Cheapest",
    passengers: int = 1,
) -> dict:
    """Search the web for flights matching route, date, cabin class, and priority (Cheapest/Popular/Fastest)."""
    return search_web_flights(
        origin=origin,
        destination=destination,
        departure_date=departure_date,
        cabin_class=cabin_class,
        preference=preference,
        passengers=passengers,
    )


@tool
def get_weather_tool(location: str, date: Optional[str] = None) -> dict:
    """Get live weather conditions and daily forecast for a city or location."""
    return fetch_weather(location=location, target_date=date)


@tool
def book_hotel_room_tool(
    location: str,
    check_in_date: str,
    check_out_date: str,
    guests: int,
    preference: str = "Popular",
    room_type: str = "standard",
    selected_hotel: Optional[str] = None,
) -> dict:
    """Book a hotel room with validated reservation details."""
    return book_hotel_room(
        {
            "location": location,
            "check_in_date": check_in_date,
            "check_out_date": check_out_date,
            "guests": guests,
            "preference": preference,
            "room_type": room_type,
            "selected_hotel": selected_hotel,
        }
    )


@tool
def book_clinical_appointment_tool(
    specialty_or_doctor: str,
    preferred_date: str,
    patient_name: str,
    time_preference: str = "any available",
    reason: Optional[str] = None,
) -> dict:
    """Book a clinical appointment with a doctor or medical specialty."""
    return book_clinical_appointment(
        {
            "specialty_or_doctor": specialty_or_doctor,
            "preferred_date": preferred_date,
            "patient_name": patient_name,
            "time_preference": time_preference,
            "reason": reason,
        }
    )


@tool
def book_meeting_room_tool(
    date: str,
    start_time: str,
    duration_minutes: int,
    capacity: int,
    av_equipment: str = "standard display",
) -> dict:
    """Reserve a meeting or conference room for a team session."""
    return book_meeting_room(
        {
            "date": date,
            "start_time": start_time,
            "duration_minutes": duration_minutes,
            "capacity": capacity,
            "av_equipment": av_equipment,
        }
    )


@tool
def book_flight_tool(
    origin: str,
    destination: str,
    departure_date: str,
    cabin_class: str = "Economy",
    preference: str = "Cheapest",
    passengers: int = 1,
    selected_flight: Optional[str] = None,
) -> dict:
    """Book a selected flight option with validated passenger and route details."""
    return book_flight(
        {
            "origin": origin,
            "destination": destination,
            "departure_date": departure_date,
            "cabin_class": cabin_class,
            "preference": preference,
            "passengers": passengers,
            "selected_flight": selected_flight,
        }
    )


AVAILABILITY_TOOLS = [
    check_hotel_availability,
    find_clinical_slots,
    check_meeting_room_availability,
    search_flights_tool,
]

BOOKING_TOOLS = [
    book_hotel_room_tool,
    book_clinical_appointment_tool,
    book_meeting_room_tool,
    book_flight_tool,
]

UTILITY_TOOLS = [get_weather_tool]

ALL_TOOLS = AVAILABILITY_TOOLS + BOOKING_TOOLS + UTILITY_TOOLS

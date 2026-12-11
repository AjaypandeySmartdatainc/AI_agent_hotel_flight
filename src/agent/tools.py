"""LangChain @tool definitions for availability checks, web flight search, weather, and booking."""

from typing import Optional

from langchain_core.tools import tool

from agent.services import (
    book_clinical_appointment,
    book_flight,
    book_hotel_room,
    fetch_weather,
    search_web_clinical_options,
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
    reason: Optional[str] = None,
    clinic_location: Optional[str] = None,
    time_preference: str = "any available",
) -> dict:
    """Search the web for doctors, hospitals, and disease information, and return ranked options with links."""
    return search_web_clinical_options(
        specialty_or_doctor=specialty_or_doctor,
        preferred_date=preferred_date,
        reason=reason,
        location=clinic_location,
        time_preference=time_preference,
    )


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
    clinic_location: Optional[str] = None,
) -> dict:
    """Book a clinical appointment with a doctor or medical specialty."""
    return book_clinical_appointment(
        {
            "specialty_or_doctor": specialty_or_doctor,
            "preferred_date": preferred_date,
            "patient_name": patient_name,
            "time_preference": time_preference,
            "reason": reason,
            "clinic_location": clinic_location,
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
    search_flights_tool,
]

BOOKING_TOOLS = [
    book_hotel_room_tool,
    book_clinical_appointment_tool,
    book_flight_tool,
]

UTILITY_TOOLS = [get_weather_tool]

ALL_TOOLS = AVAILABILITY_TOOLS + BOOKING_TOOLS + UTILITY_TOOLS

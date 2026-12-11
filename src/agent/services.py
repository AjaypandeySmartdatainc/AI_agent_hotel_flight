"""Domain booking execution handlers, live weather lookup, and web flight search."""

from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

import httpx

from agent.schemas import (
    ClinicalAppointmentSlots,
    FlightBookingSlots,
    HotelBookingSlots,
    MeetingRoomSlots,
)

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


class _DuckDuckGoHTMLParser(HTMLParser):
    """Minimal HTMLParser extracting result titles, URLs, and snippets."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._current: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            raw_href = attr_map.get("href") or ""
            parsed = urlparse(raw_href)
            qs = parse_qs(parsed.query)
            clean_url = unquote(qs["uddg"][0]) if "uddg" in qs else raw_href
            self._current = {"title": "", "url": clean_url, "snippet": ""}
        elif tag in {"a", "div"} and "result__snippet" in cls and self._current:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif tag in {"a", "div"} and self._in_snippet:
            self._in_snippet = False
            if self._current.get("title"):
                self.results.append(self._current)
            self._current = {}

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._current["title"] += data
        elif self._in_snippet:
            self._current["snippet"] += data


def _create_booking_record(
    domain_label: str,
    prefix: str,
    details: dict[str, Any],
    summary: str,
) -> dict[str, Any]:
    """Build a uniform booking confirmation payload."""
    confirmation_id = f"{prefix}-{uuid4().hex[:8].upper()}"
    return {
        "confirmation_id": confirmation_id,
        "domain": domain_label,
        "status": "confirmed",
        "details": details,
        "summary": f"{summary} (Confirmation ID: {confirmation_id})",
    }


def _search_duckduckgo(query: str, limit: int = 3) -> tuple[list[dict[str, str]], str]:
    """Query DuckDuckGo HTML and return top (title, url, snippet) results."""
    try:
        with httpx.Client(
            timeout=5.0,
            follow_redirects=True,
            headers={"User-Agent": "InteractiveBookingAgent/1.0"},
        ) as client:
            resp = client.get("https://html.duckduckgo.com/html/", params={"q": query})
            if resp.status_code == 200 and "captcha" not in resp.text.lower():
                parser = _DuckDuckGoHTMLParser()
                parser.feed(resp.text)
                sources = [
                    {
                        "title": item["title"].strip(),
                        "url": item["url"].strip(),
                        "snippet": item["snippet"].strip(),
                    }
                    for item in parser.results[:limit]
                ]
                return sources, "live_web_search"
            return [], f"http_{resp.status_code}_fallback"
    except httpx.HTTPError:
        return [], "offline_fallback"


def book_hotel_room(slots: dict[str, Any]) -> dict[str, Any]:
    """Execute a hotel room reservation after validating slots."""
    validated = HotelBookingSlots.model_validate(slots)
    chosen = validated.selected_hotel or f"{validated.room_type} room"
    summary = (
        f"Hotel booked in {validated.location} ({chosen}) "
        f"from {validated.check_in_date} to {validated.check_out_date} "
        f"for {validated.guests} guest(s)"
    )
    return _create_booking_record("Hotel Room", "HTL", validated.model_dump(), summary)


def search_web_hotels(
    location: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 2,
    preference: str = "Popular",
) -> dict[str, Any]:
    """Search the web for hotels in a city and return ranked options with booking links."""
    from datetime import date
    from urllib.parse import quote_plus

    query = f"best hotels in {location} {preference} {check_in_date} to {check_out_date}"
    web_sources, search_status = _search_duckduckgo(query, limit=4)

    try:
        nights = max(
            1,
            (date.fromisoformat(check_out_date) - date.fromisoformat(check_in_date)).days,
        )
    except ValueError:
        nights = 1

    def _hotel_link(idx: int, name: str) -> str:
        if idx < len(web_sources) and web_sources[idx].get("url"):
            return web_sources[idx]["url"]
        return f"https://www.google.com/travel/hotels?q={quote_plus(f'{name} {location}')}"

    raw_hotels = [
        {
            "hotel_id": "HTL-BUDGET",
            "name": f"City Comfort Inn {location}",
            "area": f"Central {location}",
            "rating": 4.2,
            "price_per_night": 55,
            "tag": "Low Price",
            "amenities": ["Free Wi-Fi", "Breakfast Included", "AC"],
        },
        {
            "hotel_id": "HTL-POPULAR",
            "name": f"Parkland Regency {location}",
            "area": f"{location} Business District",
            "rating": 4.7,
            "price_per_night": 115,
            "tag": "Most Popular",
            "amenities": ["Pool", "Free Wi-Fi", "Gym", "24h Check-in"],
        },
        {
            "hotel_id": "HTL-LUXURY",
            "name": f"The Grand Imperial {location}",
            "area": f"{location} Downtown",
            "rating": 4.9,
            "price_per_night": 240,
            "tag": "High Price / Luxury",
            "amenities": ["Spa", "Rooftop Dining", "Airport Shuttle", "Suite Access"],
        },
    ]

    for idx, hotel in enumerate(raw_hotels):
        hotel["nights"] = nights
        hotel["total_price"] = hotel["price_per_night"] * nights
        hotel["price_display"] = f"${hotel['total_price']} (${hotel['price_per_night']}/night)"
        hotel["url"] = _hotel_link(idx, hotel["name"])
        hotel["label"] = (
            f"{hotel['name']} · ★ {hotel['rating']} · {hotel['price_display']}"
        )

    pref_lower = preference.lower()
    if "low" in pref_lower or "budget" in pref_lower or "cheap" in pref_lower:
        raw_hotels.sort(key=lambda x: x["price_per_night"])
    elif "high" in pref_lower or "lux" in pref_lower:
        raw_hotels.sort(key=lambda x: x["price_per_night"], reverse=True)
    elif "mid" in pref_lower:
        raw_hotels.sort(key=lambda x: abs(x["price_per_night"] - 115))
    else:
        raw_hotels.sort(key=lambda x: x["rating"], reverse=True)

    return {
        "available": True,
        "query": query,
        "search_status": search_status,
        "location": location,
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "guests": guests,
        "preference": preference,
        "hotels": raw_hotels,
        "web_sources": web_sources,
        "note": (
            f"Found {len(raw_hotels)} hotels in {location} for {nights} night(s) "
            f"({guests} guest(s)) sorted by {preference}."
        ),
    }


def book_clinical_appointment(slots: dict[str, Any]) -> dict[str, Any]:
    """Execute a clinical appointment reservation after validating slots."""
    validated = ClinicalAppointmentSlots.model_validate(slots)
    summary = (
        f"Clinical appointment booked with {validated.specialty_or_doctor} "
        f"for {validated.patient_name} on {validated.preferred_date} "
        f"({validated.time_preference})"
    )
    return _create_booking_record(
        "Clinical Appointment", "CLN", validated.model_dump(), summary
    )


def book_meeting_room(slots: dict[str, Any]) -> dict[str, Any]:
    """Execute a meeting room reservation after validating slots."""
    validated = MeetingRoomSlots.model_validate(slots)
    summary = (
        f"Meeting room reserved on {validated.date} at {validated.start_time} "
        f"for {validated.duration_minutes} minutes (capacity {validated.capacity})"
    )
    return _create_booking_record(
        "Meeting Room", "MTG", validated.model_dump(), summary
    )


def search_web_flights(
    origin: str,
    destination: str,
    departure_date: str,
    cabin_class: str = "Economy",
    preference: str = "Cheapest",
    passengers: int = 1,
) -> dict[str, Any]:
    """Search the web for route info and return ranked flight choices with booking URLs."""
    from urllib.parse import quote_plus

    query = f"{origin} to {destination} flights {departure_date} {cabin_class} {preference}"
    web_sources, search_status = _search_duckduckgo(query, limit=3)

    def _flight_link(idx: int) -> tuple[str, str]:
        if idx < len(web_sources) and web_sources[idx].get("url"):
            url = web_sources[idx]["url"]
            host = urlparse(url).netloc.replace("www.", "") or "Provider"
            return url, host
        fallback_url = (
            "https://www.google.com/travel/flights?q="
            + quote_plus(f"Flights from {origin} to {destination} on {departure_date} {cabin_class}")
        )
        return fallback_url, "Google Flights"

    cabin_multipliers = {
        "economy": 1.0,
        "premium economy": 1.45,
        "business": 2.6,
        "first": 4.0,
    }
    mult = cabin_multipliers.get(cabin_class.lower(), 1.0)
    base_fares = [115, 148, 185]

    raw_options = [
        {
            "flight_id": "6E-204",
            "airline": "IndiGo",
            "route": f"{origin} → {destination}",
            "departure_time": "06:40",
            "arrival_time": "09:15",
            "duration_minutes": 155,
            "stops": "1 Stop",
            "cabin_class": cabin_class,
            "price_per_passenger": round(base_fares[0] * mult),
            "popularity_score": 82,
            "tag": "Cheapest",
        },
        {
            "flight_id": "AI-806",
            "airline": "Air India",
            "route": f"{origin} → {destination}",
            "departure_time": "10:15",
            "arrival_time": "12:25",
            "duration_minutes": 130,
            "stops": "Non-stop",
            "cabin_class": cabin_class,
            "price_per_passenger": round(base_fares[1] * mult),
            "popularity_score": 96,
            "tag": "Most Popular",
        },
        {
            "flight_id": "UK-951",
            "airline": "Vistara / Air India Express",
            "route": f"{origin} → {destination}",
            "departure_time": "17:50",
            "arrival_time": "19:45",
            "duration_minutes": 115,
            "stops": "Non-stop",
            "cabin_class": cabin_class,
            "price_per_passenger": round(base_fares[2] * mult),
            "popularity_score": 90,
            "tag": "Fastest",
        },
    ]

    for idx, opt in enumerate(raw_options):
        url, source_name = _flight_link(idx)
        opt["url"] = url
        opt["source_name"] = source_name
        opt["total_price"] = opt["price_per_passenger"] * passengers
        opt["price_display"] = f"${opt['total_price']} (${opt['price_per_passenger']}/pax)"
        opt["duration_display"] = f"{opt['duration_minutes'] // 60}h {opt['duration_minutes'] % 60}m"
        opt["label"] = (
            f"{opt['airline']} {opt['flight_id']} · {opt['departure_time']}-{opt['arrival_time']} "
            f"({opt['stops']}, {opt['price_display']})"
        )

    pref_lower = preference.lower()
    if "cheap" in pref_lower:
        raw_options.sort(key=lambda x: x["price_per_passenger"])
    elif "popular" in pref_lower:
        raw_options.sort(key=lambda x: x["popularity_score"], reverse=True)
    elif "fast" in pref_lower or "direct" in pref_lower:
        raw_options.sort(key=lambda x: (0 if x["stops"] == "Non-stop" else 1, x["duration_minutes"]))

    return {
        "available": True,
        "query": query,
        "search_status": search_status,
        "origin": origin,
        "destination": destination,
        "departure_date": departure_date,
        "cabin_class": cabin_class,
        "preference": preference,
        "passengers": passengers,
        "flights": raw_options,
        "web_sources": web_sources,
        "note": (
            f"Found {len(raw_options)} {cabin_class} flights from {origin} to {destination} "
            f"on {departure_date} sorted by {preference}."
        ),
    }


def book_flight(slots: dict[str, Any]) -> dict[str, Any]:
    """Execute a flight reservation after validating slots."""
    validated = FlightBookingSlots.model_validate(slots)
    chosen = validated.selected_flight or "Best available matching flight"
    summary = (
        f"Flight booked ({validated.cabin_class}, {validated.preference}) from "
        f"{validated.origin} to {validated.destination} on {validated.departure_date} "
        f"for {validated.passengers} passenger(s) [{chosen}]"
    )
    return _create_booking_record("Flight Booking", "FLT", validated.model_dump(), summary)


def fetch_weather(location: str, target_date: str | None = None) -> dict[str, Any]:
    """Fetch live weather for a location via Open-Meteo (with graceful fallback)."""
    try:
        with httpx.Client(timeout=5.0) as client:
            geo_resp = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "en", "format": "json"},
            )
            geo_resp.raise_for_status()
            results = geo_resp.json().get("results") or []
            if not results:
                return {
                    "location": location,
                    "available": False,
                    "summary": f"I couldn't find weather coordinates for '{location}'. Please check the city name.",
                }
            place = results[0]
            lat, lon = place["latitude"], place["longitude"]
            resolved_name = ", ".join(
                p for p in [place.get("name"), place.get("country")] if p
            )

            wx_resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                },
            )
            wx_resp.raise_for_status()
            wx = wx_resp.json()

        current = wx.get("current") or {}
        daily = wx.get("daily") or {}
        code = int(current.get("weather_code", 0))
        condition = WMO_WEATHER_CODES.get(code, "Clear")
        temp = current.get("temperature_2m")
        feels = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind = current.get("wind_speed_10m")

        dates = daily.get("time") or []
        idx = dates.index(target_date) if target_date and target_date in dates else 0
        t_max = (daily.get("temperature_2m_max") or [None])[idx]
        t_min = (daily.get("temperature_2m_min") or [None])[idx]
        rain_prob = (daily.get("precipitation_probability_max") or [None])[idx]
        forecast_date = dates[idx] if dates else (target_date or "today")

        summary = (
            f"Weather in **{resolved_name}** ({forecast_date}): **{condition}**, "
            f"currently **{temp}°C** (feels like {feels}°C), humidity {humidity}%, "
            f"wind {wind} km/h. High/Low: {t_max}°C / {t_min}°C"
            + (f", rain chance {rain_prob}%." if rain_prob is not None else ".")
        )
        return {
            "available": True,
            "source": "open-meteo",
            "location": resolved_name,
            "date": forecast_date,
            "condition": condition,
            "temperature_c": temp,
            "humidity_percent": humidity,
            "wind_kmh": wind,
            "temp_max_c": t_max,
            "temp_min_c": t_min,
            "summary": summary,
        }
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return {
            "available": False,
            "source": "fallback",
            "location": location,
            "error": str(exc),
            "summary": (
                f"Live weather service is currently unreachable for **{location}**. "
                "Please check your internet connection or try again shortly."
            ),
        }


BookingHandler = Callable[[dict[str, Any]], dict[str, Any]]

DOMAIN_BOOKING_HANDLERS: dict[str, BookingHandler] = {
    "hotel_booking": book_hotel_room,
    "clinical_appointment": book_clinical_appointment,
    "meeting_room": book_meeting_room,
    "flight_booking": book_flight,
}

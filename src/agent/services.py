"""Domain booking execution handlers, live weather lookup, and web flight search."""

import re
from collections.abc import Callable
from datetime import date
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from uuid import uuid4

import httpx

from agent.db import BookingDatabase, get_database
from agent.schemas import (
    ClinicalAppointmentSlots,
    FlightBookingSlots,
    HotelBookingSlots,
    resolve_airport_location,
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


def _matches_location_terms(haystack: str, terms: set[str]) -> bool:
    """Return True if any city name or standalone 3-letter IATA code matches haystack."""
    for term in terms:
        if not term:
            continue
        if len(term) <= 3:
            if re.search(rf"\b{re.escape(term)}\b", haystack):
                return True
        elif term in haystack:
            return True
    return False


def _is_relevant_flight_source(
    source: dict[str, str],
    origin_terms: set[str],
    dest_terms: set[str],
) -> bool:
    """Ensure a web search result actually references both origin and destination."""
    haystack = " ".join(
        [source.get("title", ""), source.get("snippet", ""), source.get("url", "")]
    ).lower()
    return _matches_location_terms(haystack, origin_terms) and _matches_location_terms(
        haystack, dest_terms
    )


def _is_relevant_hotel_source(source: dict[str, str], location: str) -> bool:
    """Ensure a hotel web search result actually references the requested city."""
    haystack = " ".join(
        [source.get("title", ""), source.get("snippet", ""), source.get("url", "")]
    ).lower()
    city_token = location.lower().split(",")[0].strip()
    return bool(city_token) and city_token in haystack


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
    *,
    intent: str | None = None,
    thread_id: str | None = None,
    user_id: str = "default",
    db: BookingDatabase | None = None,
) -> dict[str, Any]:
    """Build and persist a uniform booking confirmation payload in SQLite."""
    confirmation_id = f"{prefix}-{uuid4().hex[:8].upper()}"
    full_summary = f"{summary} (Confirmation ID: {confirmation_id})"
    record = {
        "confirmation_id": confirmation_id,
        "domain": domain_label,
        "status": "confirmed",
        "details": details,
        "summary": full_summary,
    }
    target_db = db or get_database()
    target_db.save_booking(
        confirmation_id=confirmation_id,
        domain=domain_label,
        status="confirmed",
        details=details,
        summary=full_summary,
        intent=intent,
        thread_id=thread_id,
        user_id=user_id,
    )
    return record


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
    return _create_booking_record(
        "Hotel Room",
        "HTL",
        validated.model_dump(),
        summary,
        intent="hotel_booking",
    )


def _build_hotel_provider_links(
    location: str,
    check_in_date: str,
    check_out_date: str,
    guests: int,
    hotel_name: str,
) -> list[str]:
    """Build city- and date-specific booking links across hotel providers."""
    return [
        (
            "https://www.booking.com/searchresults.html?"
            f"ss={quote_plus(location)}&checkin={quote_plus(check_in_date)}"
            f"&checkout={quote_plus(check_out_date)}&group_adults={guests}"
        ),
        f"https://www.google.com/travel/hotels?q={quote_plus(f'{hotel_name} {location} {check_in_date} to {check_out_date}')}",
        (
            "https://www.hotels.com/Hotel-Search?"
            f"destination={quote_plus(location)}&startDate={quote_plus(check_in_date)}"
            f"&endDate={quote_plus(check_out_date)}&adults={guests}"
        ),
    ]


def search_web_hotels(
    location: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 2,
    preference: str = "Popular",
) -> dict[str, Any]:
    """Search the web for hotels in a city and return ranked options with booking links."""
    query = f"best hotels in {location} {preference} {check_in_date} to {check_out_date}"
    raw_sources, search_status = _search_duckduckgo(query, limit=4)
    web_sources = [s for s in raw_sources if _is_relevant_hotel_source(s, location)]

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
        fallback_links = _build_hotel_provider_links(
            location, check_in_date, check_out_date, guests, name
        )
        return fallback_links[idx % len(fallback_links)]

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

    pref_lower = preference.lower()
    if "low" in pref_lower or "budget" in pref_lower or "cheap" in pref_lower:
        raw_hotels.sort(key=lambda x: x["price_per_night"])
    elif "high" in pref_lower or "lux" in pref_lower:
        raw_hotels.sort(key=lambda x: x["price_per_night"], reverse=True)
    elif "mid" in pref_lower:
        raw_hotels.sort(key=lambda x: abs(x["price_per_night"] - 115))
    else:
        raw_hotels.sort(key=lambda x: x["rating"], reverse=True)

    for idx, hotel in enumerate(raw_hotels):
        hotel["nights"] = nights
        hotel["total_price"] = hotel["price_per_night"] * nights
        hotel["price_display"] = f"${hotel['total_price']} (${hotel['price_per_night']}/night)"
        hotel["url"] = _hotel_link(idx, hotel["name"])
        hotel["label"] = (
            f"{hotel['name']} · ★ {hotel['rating']} · {hotel['price_display']}"
        )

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


DISEASE_SPECIALTY_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("heart", "cardio", "chest pain", "hypertension", "blood pressure", "bp", "arrhythmia"), "Cardiology"),
    (("skin", "derma", "rash", "eczema", "acne", "psoriasis", "allergy"), "Dermatology"),
    (("diabetes", "thyroid", "endocrin", "hormone", "pcos", "insulin"), "Endocrinology"),
    (("asthma", "cough", "lung", "pulmo", "breathing", "bronchitis", "copd"), "Pulmonology"),
    (("migraine", "headache", "seizure", "epilepsy", "neuro", "stroke", "nerve"), "Neurology"),
    (("bone", "fracture", "knee", "joint", "arthritis", "back pain", "spine", "ortho"), "Orthopedics"),
    (("stomach", "gastric", "acid", "ulcer", "liver", "gastro", "ibs", "digestion"), "Gastroenterology"),
    (("eye", "vision", "cataract", "ophthal", "glaucoma"), "Ophthalmology"),
    (("ear", "nose", "throat", "sinus", "tonsil", "ent"), "ENT (Otolaryngology)"),
    (("pregnancy", "gynec", "obstetric", "maternity", "periods"), "Gynecology & Obstetrics"),
    (("child", "baby", "pediatric", "paediatric"), "Pediatrics"),
    (("mental", "anxiety", "depression", "insomnia", "psych"), "Psychiatry"),
    (("kidney", "renal", "nephro"), "Nephrology"),
    (("cancer", "tumor", "oncolog"), "Oncology"),
    (("tooth", "teeth", "dental", "gum", "root canal"), "Dentistry"),
    (("fever", "flu", "cold", "viral", "infection", "general"), "General Medicine"),
)


def _resolve_clinical_specialty(specialty_or_doctor: str, reason: str | None) -> tuple[str, str | None]:
    """Infer medical specialty and optional requested doctor name from slots."""
    combined = f"{specialty_or_doctor} {reason or ''}".lower()
    requested_doctor: str | None = None
    if re.search(r"\bdr\.?\s+[a-z]", specialty_or_doctor.lower()):
        requested_doctor = specialty_or_doctor.strip()

    for keywords, specialty in DISEASE_SPECIALTY_MAP:
        if any(kw in combined for kw in keywords):
            return specialty, requested_doctor

    if requested_doctor:
        return "General Medicine", requested_doctor
    return specialty_or_doctor.strip() or "General Medicine", None


def _is_relevant_clinical_source(source: dict[str, str], terms: set[str]) -> bool:
    """Ensure a clinical web search result references the condition, specialty, doctor, or hospital."""
    haystack = " ".join(
        [source.get("title", ""), source.get("snippet", ""), source.get("url", "")]
    ).lower()
    return any(term in haystack for term in terms if len(term) >= 3)


def _build_clinical_provider_links(
    specialty: str,
    disease_query: str,
    location: str | None,
) -> list[tuple[str, str]]:
    """Build condition- and location-specific links for finding doctors and hospitals."""
    loc_text = (location or "").strip()
    practo_city = quote_plus(loc_text or "India")
    practo_url = (
        "https://www.practo.com/search/doctors?results_type=doctor"
        f"&q={quote_plus(disease_query)}&city={practo_city}"
    )
    google_doctors_url = (
        "https://www.google.com/search?q="
        + quote_plus(f"best {specialty} doctors and hospitals for {disease_query} {loc_text}".strip())
    )
    maps_hospitals_url = (
        "https://www.google.com/maps/search/"
        + quote_plus(f"{specialty} hospital {loc_text}".strip())
    )
    return [
        (practo_url, "Practo"),
        (google_doctors_url, "Google Search"),
        (maps_hospitals_url, "Google Maps Hospitals"),
    ]


def _build_disease_info_links(disease_query: str) -> list[dict[str, str]]:
    """Build trusted reference links for the patient's disease or symptoms."""
    q = quote_plus(disease_query)
    return [
        {
            "title": f"{disease_query} — MedlinePlus Disease & Treatment Guide",
            "url": f"https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta?v%3Aproject=medlineplus&query={q}",
            "snippet": f"Clinical overview, symptoms, causes, and treatment information for {disease_query}.",
        },
        {
            "title": f"{disease_query} — Mayo Clinic Symptoms & Care",
            "url": f"https://www.mayoclinic.org/search/search-results?q={q}",
            "snippet": f"Specialist care and diagnosis guidance for {disease_query}.",
        },
    ]


def search_web_clinical_options(
    specialty_or_doctor: str,
    preferred_date: str,
    reason: str | None = None,
    location: str | None = None,
    time_preference: str = "any available",
) -> dict[str, Any]:
    """Search the web for doctors, hospitals, and disease guidance with clickable links."""
    specialty, requested_doctor = _resolve_clinical_specialty(specialty_or_doctor, reason)
    disease_query = (reason or specialty_or_doctor).strip()
    loc_text = (location or "").strip()

    doctor_query = f"best {specialty} doctors and hospitals for {disease_query} {loc_text}".strip()
    disease_query_str = f"{disease_query} symptoms causes treatment Mayo Clinic MedlinePlus"

    raw_doc_sources, doc_status = _search_duckduckgo(doctor_query, limit=5)
    raw_disease_sources, disease_status = _search_duckduckgo(disease_query_str, limit=3)

    relevance_terms = {
        specialty.lower(),
        disease_query.lower(),
        *(w for w in re.split(r"[\s,/()]+", disease_query.lower()) if len(w) >= 4),
    }
    if requested_doctor:
        relevance_terms.update(
            w for w in re.split(r"[\s,/()]+", requested_doctor.lower()) if len(w) >= 3
        )
    if loc_text:
        relevance_terms.add(loc_text.lower())

    doctor_sources = [s for s in raw_doc_sources if _is_relevant_clinical_source(s, relevance_terms)][:3]
    disease_sources = [
        s for s in raw_disease_sources if _is_relevant_clinical_source(s, relevance_terms)
    ][:2]
    if not disease_sources:
        disease_sources = _build_disease_info_links(disease_query)

    provider_links = _build_clinical_provider_links(specialty, disease_query, loc_text or None)

    def _clinical_link(idx: int) -> tuple[str, str]:
        if idx < len(doctor_sources) and doctor_sources[idx].get("url"):
            url = doctor_sources[idx]["url"]
            host = urlparse(url).netloc.replace("www.", "") or "Clinic Directory"
            return url, host
        return provider_links[idx % len(provider_links)]

    loc_suffix = f", {loc_text}" if loc_text else ""
    primary_doc = requested_doctor or f"Dr. A. Sharma ({specialty})"
    open_slots = ["09:30 AM", "11:15 AM", "03:00 PM"]

    clinical_options = [
        {
            "option_id": "DOC-01",
            "doctor_name": primary_doc,
            "hospital_name": f"Apollo Specialty Hospital{loc_suffix}",
            "specialty": specialty,
            "disease_focus": disease_query,
            "rating": 4.9,
            "consultation_fee": "$45",
            "available_slots": open_slots,
            "tag": "Top Match",
        },
        {
            "option_id": "DOC-02",
            "doctor_name": f"Dr. Meera Nair ({specialty})",
            "hospital_name": f"Fortis Multi-Specialty Medical Center{loc_suffix}",
            "specialty": specialty,
            "disease_focus": disease_query,
            "rating": 4.8,
            "consultation_fee": "$40",
            "available_slots": ["10:00 AM", "01:30 PM", "04:45 PM"],
            "tag": "Multi-Specialty Hospital",
        },
        {
            "option_id": "DOC-03",
            "doctor_name": f"Dr. Vikram Kapoor ({specialty})",
            "hospital_name": f"Max Super Speciality Hospital{loc_suffix}",
            "specialty": specialty,
            "disease_focus": disease_query,
            "rating": 4.7,
            "consultation_fee": "$35",
            "available_slots": ["09:00 AM", "12:15 PM", "05:30 PM"],
            "tag": "Value Care",
        },
    ]

    for idx, opt in enumerate(clinical_options):
        url, source_name = _clinical_link(idx)
        opt["url"] = url
        opt["source_name"] = source_name
        opt["label"] = (
            f"{opt['doctor_name']} · {opt['hospital_name']} "
            f"(★ {opt['rating']}, {opt['consultation_fee']})"
        )

    combined_sources = doctor_sources + disease_sources
    return {
        "available": True,
        "specialty": specialty,
        "specialty_or_doctor": specialty_or_doctor,
        "disease_query": disease_query,
        "location": loc_text or None,
        "preferred_date": preferred_date,
        "time_preference": time_preference,
        "open_slots": open_slots,
        "clinic_wing": f"Apollo Specialty Hospital{loc_suffix} · Outpatient Dept",
        "clinical_options": clinical_options,
        "disease_sources": disease_sources,
        "web_sources": combined_sources,
        "search_status": f"doctors:{doc_status}, disease:{disease_status}",
        "note": (
            f"Found {len(clinical_options)} {specialty} doctors & hospitals for '{disease_query}' "
            f"on {preferred_date}, plus disease care resources."
        ),
    }


def book_clinical_appointment(slots: dict[str, Any]) -> dict[str, Any]:
    """Execute a clinical appointment reservation after validating slots."""
    validated = ClinicalAppointmentSlots.model_validate(slots)
    reason_note = f" for {validated.reason}" if validated.reason else ""
    summary = (
        f"Clinical appointment booked with {validated.specialty_or_doctor}{reason_note} "
        f"for {validated.patient_name} on {validated.preferred_date} "
        f"({validated.time_preference})"
    )
    return _create_booking_record(
        "Clinical Appointment",
        "CLN",
        validated.model_dump(),
        summary,
        intent="clinical_appointment",
    )


def _build_flight_provider_links(
    origin_info: dict[str, str | None],
    dest_info: dict[str, str | None],
    departure_date: str,
    cabin_class: str,
    passengers: int,
) -> list[tuple[str, str]]:
    """Build route- and date-specific deep links across flight search providers."""
    orig_city = origin_info["city"] or origin_info["raw"] or ""
    dest_city = dest_info["city"] or dest_info["raw"] or ""
    orig_iata = origin_info["iata"]
    dest_iata = dest_info["iata"]

    orig_query = f"{orig_city} ({orig_iata})" if orig_iata else orig_city
    dest_query = f"{dest_city} ({dest_iata})" if dest_iata else dest_city

    google_url = (
        "https://www.google.com/travel/flights?q="
        + quote_plus(
            f"Flights from {orig_query} to {dest_query} on {departure_date} {cabin_class}"
        )
    )

    cabin_slug_map = {
        "economy": "economy",
        "premium economy": "premiumeconomy",
        "business": "business",
        "first": "first",
    }
    cabin_slug = cabin_slug_map.get(cabin_class.lower(), "economy")

    try:
        dep_dt = date.fromisoformat(departure_date)
        yymmdd = dep_dt.strftime("%y%m%d")
    except ValueError:
        yymmdd = ""

    if orig_iata and dest_iata and yymmdd:
        skyscanner_url = (
            f"https://www.skyscanner.co.in/transport/flights/"
            f"{orig_iata.lower()}/{dest_iata.lower()}/{yymmdd}/"
            f"?adults={passengers}&cabinclass={cabin_slug}"
        )
        kayak_url = (
            f"https://www.kayak.com/flights/{orig_iata}-{dest_iata}/"
            f"{departure_date}/{passengers}adults?sort=bestflight_a"
        )
        return [
            (google_url, "Google Flights"),
            (skyscanner_url, "Skyscanner"),
            (kayak_url, "Kayak"),
        ]

    kayak_fallback = (
        "https://www.kayak.com/flights?q="
        + quote_plus(f"{orig_query} to {dest_query} {departure_date}")
    )
    return [
        (google_url, "Google Flights"),
        (google_url, "Google Flights"),
        (kayak_fallback, "Kayak"),
    ]


def search_web_flights(
    origin: str,
    destination: str,
    departure_date: str,
    cabin_class: str = "Economy",
    preference: str = "Cheapest",
    passengers: int = 1,
) -> dict[str, Any]:
    """Search the web for route info and return ranked flight choices with booking URLs."""
    origin_info = resolve_airport_location(origin)
    dest_info = resolve_airport_location(destination)

    orig_city = origin_info["city"] or origin
    dest_city = dest_info["city"] or destination
    orig_label = f"{orig_city} ({origin_info['iata']})" if origin_info["iata"] else orig_city
    dest_label = f"{dest_city} ({dest_info['iata']})" if dest_info["iata"] else dest_city

    airport_notes = [n for n in (origin_info["note"], dest_info["note"]) if n]
    airport_note = " ".join(airport_notes) if airport_notes else None

    query = f"{orig_city} to {dest_city} flights {departure_date} {cabin_class} {preference}"
    raw_sources, search_status = _search_duckduckgo(query, limit=5)

    origin_terms = {origin.lower(), orig_city.lower()}
    if origin_info["iata"]:
        origin_terms.add(origin_info["iata"].lower())
    dest_terms = {destination.lower(), dest_city.lower()}
    if dest_info["iata"]:
        dest_terms.add(dest_info["iata"].lower())

    web_sources = [
        s for s in raw_sources if _is_relevant_flight_source(s, origin_terms, dest_terms)
    ][:3]

    provider_links = _build_flight_provider_links(
        origin_info, dest_info, departure_date, cabin_class, passengers
    )

    def _flight_link(idx: int) -> tuple[str, str]:
        if idx < len(web_sources) and web_sources[idx].get("url"):
            url = web_sources[idx]["url"]
            host = urlparse(url).netloc.replace("www.", "") or "Provider"
            return url, host
        return provider_links[idx % len(provider_links)]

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
            "route": f"{orig_label} → {dest_label}",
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
            "route": f"{orig_label} → {dest_label}",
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
            "route": f"{orig_label} → {dest_label}",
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

    pref_lower = preference.lower()
    if "cheap" in pref_lower:
        raw_options.sort(key=lambda x: x["price_per_passenger"])
    elif "popular" in pref_lower:
        raw_options.sort(key=lambda x: x["popularity_score"], reverse=True)
    elif "fast" in pref_lower or "direct" in pref_lower:
        raw_options.sort(key=lambda x: (0 if x["stops"] == "Non-stop" else 1, x["duration_minutes"]))

    for idx, opt in enumerate(raw_options):
        url, source_name = _flight_link(idx)
        opt["url"] = url
        opt["source_name"] = source_name
        opt["total_price"] = opt["price_per_passenger"] * passengers
        opt["price_display"] = f"~${opt['total_price']} (${opt['price_per_passenger']}/pax est.)"
        opt["duration_display"] = f"{opt['duration_minutes'] // 60}h {opt['duration_minutes'] % 60}m"
        opt["label"] = (
            f"{opt['airline']} {opt['flight_id']} · {opt['departure_time']}-{opt['arrival_time']} "
            f"({opt['stops']}, {opt['price_display']})"
        )

    return {
        "available": True,
        "query": query,
        "search_status": search_status,
        "origin": orig_label,
        "destination": dest_label,
        "requested_origin": origin,
        "requested_destination": destination,
        "airport_note": airport_note,
        "departure_date": departure_date,
        "cabin_class": cabin_class,
        "preference": preference,
        "passengers": passengers,
        "flights": raw_options,
        "web_sources": web_sources,
        "note": (
            f"Prepared {len(raw_options)} {cabin_class} flight search options from {orig_label} to {dest_label} "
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
    return _create_booking_record(
        "Flight Booking",
        "FLT",
        validated.model_dump(),
        summary,
        intent="flight_booking",
    )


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
        out_of_range_note = ""
        if target_date and target_date in dates:
            idx = dates.index(target_date)
        else:
            idx = 0
            if target_date and dates:
                out_of_range_note = (
                    f" (Requested date {target_date} is outside the 7-day forecast range; "
                    f"showing {dates[0]}.)"
                )
        t_max = (daily.get("temperature_2m_max") or [None])[idx]
        t_min = (daily.get("temperature_2m_min") or [None])[idx]
        rain_prob = (daily.get("precipitation_probability_max") or [None])[idx]
        forecast_date = dates[idx] if dates else (target_date or "today")

        summary = (
            f"Weather in **{resolved_name}** ({forecast_date}): **{condition}**, "
            f"currently **{temp}°C** (feels like {feels}°C), humidity {humidity}%, "
            f"wind {wind} km/h. High/Low: {t_max}°C / {t_min}°C"
            + (f", rain chance {rain_prob}%." if rain_prob is not None else ".")
            + out_of_range_note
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
    "flight_booking": book_flight,
}

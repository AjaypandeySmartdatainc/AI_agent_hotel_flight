"""Tests for SQLite persistence of checkpoints, user profiles, threads, messages, bookings, and search history."""

from collections import deque
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.types import Command

from agent.db import BookingDatabase, SqliteCheckpointSaver, reset_database_cache
from agent.graph import build_graph, get_pending_interrupt, make_initial_state
from agent.llm import (
    AVAILABILITY_TOOL_MAP,
    BOOKING_TOOL_MAP,
    UTILITY_TOOL_MAP,
    build_tool_call_message,
)
from agent.schemas import ConfirmationDecision, IntentAnalysis, SlotEntry
from web.app import create_app


class _PersistenceAnalyzer:
    def __init__(self, analyses: list[IntentAnalysis]) -> None:
        self._analyses = deque(analyses)

    def analyze(
        self,
        messages: list[AnyMessage],
        current_intent: str | None,
        current_slots: dict,
    ) -> IntentAnalysis:
        assert self._analyses
        return self._analyses.popleft()

    def parse_confirmation(self, reply: str, summary: str) -> ConfirmationDecision:
        if "cancel" in reply.lower():
            return ConfirmationDecision(action="cancel")
        return ConfirmationDecision(action="confirm")

    def plan_availability_check(self, intent: str, slots: dict) -> AIMessage:
        return build_tool_call_message(intent, slots, AVAILABILITY_TOOL_MAP)

    def plan_booking_call(self, intent: str, slots: dict) -> AIMessage:
        return build_tool_call_message(intent, slots, BOOKING_TOOL_MAP)

    def plan_utility_call(self, intent: str, slots: dict) -> AIMessage:
        return build_tool_call_message(intent, slots, UTILITY_TOOL_MAP)


def _patch_offline(monkeypatch) -> None:
    class _OfflineClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None):
            raise httpx.ConnectError("offline test")

    monkeypatch.setattr("agent.services.httpx.Client", _OfflineClient)


def test_sqlite_checkpoint_resumes_across_rebuilt_graph_instances(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _patch_offline(monkeypatch)
    db_file = tmp_path / "resume_test.db"

    # First process/graph instance pauses at confirmation interrupt
    graph1 = build_graph(
        analyzer=_PersistenceAnalyzer(
            [
                IntentAnalysis(
                    intent="clinical_appointment",
                    confidence=0.96,
                    extracted_slots=[
                        SlotEntry(name="specialty_or_doctor", value="Cardiology"),
                        SlotEntry(name="reason", value="chest pain"),
                        SlotEntry(name="clinic_location", value="Delhi"),
                        SlotEntry(name="preferred_date", value="2026-12-24"),
                        SlotEntry(name="patient_name", value="Aarav Mehta"),
                    ],
                )
            ]
        ),
        db_path=db_file,
    )
    config = {"configurable": {"thread_id": "persist-thread-1", "user_id": "user-aarav"}}
    graph1.invoke(
        make_initial_state("Book cardiologist in Delhi on 2026-12-24 for Aarav Mehta"),
        config,
    )
    pending = get_pending_interrupt(graph1, config)
    assert pending is not None
    assert pending["type"] == "confirmation"

    # Simulate server restart by clearing cached DB instances and building a brand-new graph
    reset_database_cache()
    graph2 = build_graph(
        analyzer=_PersistenceAnalyzer([]),
        db_path=db_file,
    )
    pending_after_restart = get_pending_interrupt(graph2, config)
    assert pending_after_restart is not None
    assert pending_after_restart["type"] == "confirmation"

    final_state = graph2.invoke(Command(resume="confirm"), config)
    assert final_state["booking_status"] == "completed"
    conf_id = final_state["booking_result"]["confirmation_id"]
    assert conf_id.startswith("CLN-")

    # Verify user profile, thread, booking, and search history were all persisted in SQLite
    db = BookingDatabase(db_file)
    try:
        user = db.get_user("user-aarav")
        assert user is not None
        assert user["name"] == "Aarav Mehta"
        assert user["preferred_location"] == "Delhi"

        thread = db.get_thread("persist-thread-1")
        assert thread is not None
        assert thread["intent"] == "clinical_appointment"
        assert thread["booking_status"] == "completed"

        booking = db.get_booking(conf_id)
        assert booking is not None
        assert booking["user_id"] == "user-aarav"
        assert booking["thread_id"] == "persist-thread-1"
        assert booking["status"] == "confirmed"

        history = db.list_search_history(user_id="user-aarav", thread_id="persist-thread-1")
        assert len(history) == 1
        assert history[0]["domain"] == "clinical_appointment"
    finally:
        db.close()


def test_sqlite_checkpointer_list_and_delete_thread(tmp_path: Path) -> None:
    db = BookingDatabase(tmp_path / "cp_ops.db")
    try:
        saver = SqliteCheckpointSaver(db=db)
        graph = build_graph(
            analyzer=_PersistenceAnalyzer(
                [IntentAnalysis(intent="greeting", confidence=0.99)]
            ),
            checkpointer=saver,
            db=db,
        )
        cfg = {"configurable": {"thread_id": "t-del-1", "user_id": "u1"}}
        graph.invoke(make_initial_state("hi"), cfg)

        checkpoints = list(saver.list(cfg))
        assert len(checkpoints) >= 1
        assert get_pending_interrupt(graph, cfg)["type"] == "greeting"

        saver.delete_thread("t-del-1")
        assert saver.get_tuple(cfg) is None
        assert list(saver.list(cfg)) == []
    finally:
        db.close()


def test_flask_sqlite_endpoints_store_and_expose_user_bookings_threads_and_history(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _patch_offline(monkeypatch)
    db_file = tmp_path / "flask_store.db"

    analyzer = _PersistenceAnalyzer(
        [
            IntentAnalysis(
                intent="hotel_booking",
                confidence=0.97,
                extracted_slots=[
                    SlotEntry(name="location", value="Jaipur"),
                    SlotEntry(name="check_in_date", value="2026-12-20"),
                    SlotEntry(name="check_out_date", value="2026-12-22"),
                    SlotEntry(name="guests", value="2"),
                    SlotEntry(name="preference", value="Popular"),
                ],
            )
        ]
    )
    app = create_app(analyzer=analyzer, db_path=db_file)
    client = app.test_client()

    t1 = client.post(
        "/api/chat",
        json={
            "user_id": "user-priya",
            "message": "Book a popular hotel in Jaipur from 2026-12-20 to 2026-12-22 for 2 guests",
        },
    )
    d1 = t1.get_json()
    assert t1.status_code == 200
    assert d1["user_id"] == "user-priya"
    assert d1["interrupt_type"] == "hotel_selection"
    thread_id = d1["thread_id"]

    t2 = client.post(
        "/api/chat",
        json={"user_id": "user-priya", "thread_id": thread_id, "message": "HTL-POPULAR"},
    )
    assert t2.status_code == 200
    assert t2.get_json()["interrupt_type"] == "confirmation"

    t3 = client.post(
        "/api/chat",
        json={"user_id": "user-priya", "thread_id": thread_id, "message": "confirm"},
    )
    d3 = t3.get_json()
    assert t3.status_code == 200
    assert d3["booking_status"] == "completed"
    conf_id = d3["booking_result"]["confirmation_id"]

    # Query bookings API
    bookings_resp = client.get("/api/bookings?user_id=user-priya")
    assert bookings_resp.status_code == 200
    bookings = bookings_resp.get_json()["bookings"]
    assert len(bookings) == 1
    assert bookings[0]["confirmation_id"] == conf_id
    assert bookings[0]["details"]["location"] == "Jaipur"

    single_booking = client.get(f"/api/bookings/{conf_id}")
    assert single_booking.status_code == 200
    assert single_booking.get_json()["confirmation_id"] == conf_id

    # Query threads & messages API
    threads_resp = client.get("/api/threads?user_id=user-priya")
    assert threads_resp.status_code == 200
    threads = threads_resp.get_json()["threads"]
    assert len(threads) == 1
    assert threads[0]["thread_id"] == thread_id

    thread_detail = client.get(f"/api/threads/{thread_id}")
    assert thread_detail.status_code == 200
    detail_json = thread_detail.get_json()
    assert len(detail_json["messages"]) == 6  # 3 user + 3 assistant messages
    assert len(detail_json["bookings"]) == 1

    # Query & update user profile API
    user_resp = client.get("/api/users/user-priya")
    assert user_resp.status_code == 200
    user_json = user_resp.get_json()
    assert user_json["preferred_location"] == "Jaipur"
    assert user_json["preferred_hotel_tier"] == "Popular"

    put_user = client.put(
        "/api/users/user-priya",
        json={"name": "Priya Sharma", "email": "priya@example.com"},
    )
    assert put_user.status_code == 200
    assert put_user.get_json()["name"] == "Priya Sharma"
    assert put_user.get_json()["email"] == "priya@example.com"

    # Query search history API
    hist_resp = client.get("/api/history?user_id=user-priya")
    assert hist_resp.status_code == 200
    assert len(hist_resp.get_json()["history"]) == 1

    # Delete thread
    del_resp = client.delete(f"/api/threads/{thread_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/threads/{thread_id}").status_code == 404

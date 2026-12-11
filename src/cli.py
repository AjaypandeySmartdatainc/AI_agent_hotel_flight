"""Interactive CLI runner demonstrating LangGraph interrupt() / Command(resume=...) turns with SQLite persistence."""

import argparse
import sys
from uuid import uuid4

from langgraph.types import Command

from agent.db import get_database, use_database
from agent.graph import build_graph, get_pending_interrupt, make_initial_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Booking Agent CLI")
    parser.add_argument("--user", dest="user_id", default="default", help="User ID for SQLite storage")
    parser.add_argument("--thread", dest="thread_id", default=None, help="Existing thread ID to resume")
    parser.add_argument("--db", dest="db_path", default=None, help="Path to SQLite database file")
    args = parser.parse_args()

    db = get_database(args.db_path)
    db.ensure_user(args.user_id)

    try:
        graph = build_graph(db=db)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Interactive Booking Agent (Gemini + LangGraph + SQLite)")
    print(f"Database: {db.resolved_path} | User: {args.user_id}")
    print("Type 'quit' or Ctrl+C to exit.\n")

    thread_id = args.thread_id or f"cli-{uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id, "user_id": args.user_id}}

    with use_database(db):
        pending = get_pending_interrupt(graph, config) if args.thread_id else None
        if pending is not None:
            question = pending.get("question") or str(pending)
            print(f"Resuming thread {thread_id}\nAgent: {question}\n")
            user_input = input("You: ").strip()
            if not user_input or user_input.lower() in {"quit", "exit"}:
                return
            db.add_message(thread_id, "user", user_input, user_id=args.user_id)
            result = graph.invoke(Command(resume=user_input), config)
        else:
            user_input = input("You: ").strip()
            if not user_input or user_input.lower() in {"quit", "exit"}:
                return
            db.add_message(thread_id, "user", user_input, user_id=args.user_id)
            result = graph.invoke(make_initial_state(user_input), config)

        while True:
            interrupt_payload = get_pending_interrupt(graph, config)
            if interrupt_payload is None:
                final_msg = result.get("final_response") or "Done."
                db.add_message(thread_id, "assistant", final_msg, user_id=args.user_id)
                print(f"\nAgent: {final_msg}")
                print(f"(Saved to thread {thread_id})")
                break

            question = interrupt_payload.get("question") or str(interrupt_payload)
            db.add_message(thread_id, "assistant", question, user_id=args.user_id)
            print(f"\nAgent: {question}\n")
            reply = input("You: ").strip()
            if reply.lower() in {"quit", "exit"}:
                print(f"Session paused. Resume later with: --thread {thread_id} --user {args.user_id}")
                break

            db.add_message(thread_id, "user", reply, user_id=args.user_id)
            result = graph.invoke(Command(resume=reply), config)


if __name__ == "__main__":
    main()

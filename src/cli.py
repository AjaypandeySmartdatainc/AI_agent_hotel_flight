"""Interactive CLI runner demonstrating LangGraph interrupt() / Command(resume=...) turns."""

import sys
from uuid import uuid4

from langgraph.types import Command

from agent.graph import build_graph, get_pending_interrupt, make_initial_state


def main() -> None:
    try:
        graph = build_graph()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Interactive Booking Agent (Gemini + LangGraph)")
    print("Type 'quit' or Ctrl+C to exit.\n")

    user_input = input("You: ").strip()
    if not user_input or user_input.lower() in {"quit", "exit"}:
        return

    config = {"configurable": {"thread_id": f"cli-{uuid4().hex[:8]}"}}
    result = graph.invoke(make_initial_state(user_input), config)

    while True:
        interrupt_payload = get_pending_interrupt(graph, config)
        if interrupt_payload is None:
            final_msg = result.get("final_response") or "Done."
            print(f"\nAgent: {final_msg}")
            break

        question = interrupt_payload.get("question") or str(interrupt_payload)
        print(f"\nAgent: {question}\n")
        reply = input("You: ").strip()
        if reply.lower() in {"quit", "exit"}:
            print("Session ended.")
            break

        result = graph.invoke(Command(resume=reply), config)


if __name__ == "__main__":
    main()

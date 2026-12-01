"""Inspect topology without model calls; optionally trace a fresh real turn."""

import argparse
from uuid import uuid4

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from backend.core import agent, _config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Run one real question in a new thread (API cost).")
    args = parser.parse_args()
    print(agent.get_graph().draw_mermaid())
    if not args.query:
        return
    thread_id = str(uuid4())
    config = _config(thread_id)
    print("Thread ID:", thread_id)
    for update in agent.stream(
        {"messages": [HumanMessage(content=args.query)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, delta in update.items():
            print("\nNODE:", node_name)
            for msg in (delta or {}).get("messages", []):
                print("Message:", type(msg).__name__)
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    print("Tool requests:", msg.tool_calls)
                elif isinstance(msg, ToolMessage):
                    print("Tool:", msg.name, "| result characters:", len(str(msg.content)))
                else:
                    print(msg.content)
    snapshot = agent.get_state(config)
    print("\nSaved messages:", len(snapshot.values.get("messages", [])))
    print("Pending nodes:", snapshot.next)


if __name__ == "__main__":
    main()

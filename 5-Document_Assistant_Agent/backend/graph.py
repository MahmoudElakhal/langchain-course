"""Stage 3: explicit tool-calling StateGraph, independent of API clients."""
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


class AgentState(TypedDict):
    """The state shared by nodes and persisted by the checkpointer."""
    messages: Annotated[list[AnyMessage], add_messages]


def route_after_model(state: AgentState) -> Literal["tools", "__end__"]:
    """Route based on the model's structured tool requests, not its text."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END


def build_agent(model, tools, system_prompt: str, checkpointer):
    """Construct a graph once; inject dependencies to enable offline testing."""
    # Bind tool schemas once. Binding does not execute the tools.
    model_with_tools = model.bind_tools(tools)

    def call_model(state: AgentState):
        """Read the current conversation and return only the new AI message."""
        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "model")
    builder.add_conditional_edges(
        "model", route_after_model, {"tools": "tools", END: END}
    )
    builder.add_edge("tools", "model")
    return builder.compile(checkpointer=checkpointer)

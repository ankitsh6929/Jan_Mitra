from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode

from state import CitizenState
from memory import retrieve_memories, save_memory_event
from agent import llm_with_tools, SYSTEM_PROMPT
from checkpoint import checkpointer
from tools import (
    register_grievance,
    check_scheme_eligibility,
    track_application,
    book_appointment,
)
from kb import search_knowledge_base

# KB is now a TOOL — the LLM decides when to call it.
# It is no longer a node that runs on every request.
# All tools in one place — bound in agent.py, listed here for ToolNode.
ALL_TOOLS = [
    register_grievance,
    check_scheme_eligibility,
    track_application,
    book_appointment,
    search_knowledge_base,      # ← KB as tool, not a node
]

tool_node = ToolNode(ALL_TOOLS)


# ── Node: load memories ───────────────────────────────────────────────────────
def memory_node(state: CitizenState) -> CitizenState:
    actor_id = state.get("actor_id", "anonymous")
    memories = retrieve_memories(actor_id=actor_id, query=state["query"])
    state["memory_context"] = memories
    return state


# ── Node: call the LLM agent ──────────────────────────────────────────────────
def agent_node(state: CitizenState) -> CitizenState:
    """
    Build prompt from memory context + messages and invoke LLM.
    KB is no longer pre-fetched — the LLM calls search_knowledge_base
    as a tool whenever it needs factual government information.
    """
    memory_section = (
        f"\n\n## Your memory of this user:\n{state['memory_context']}"
        if state.get("memory_context")
        else ""
    )

    system_content = SYSTEM_PROMPT + memory_section

    messages = [SystemMessage(content=system_content)] + state["messages"]
    response = llm_with_tools.invoke(messages)

    state["messages"] = state["messages"] + [response]

    # Extract plain text for easy access
    if isinstance(response.content, str):
        state["response"] = response.content
    elif isinstance(response.content, list):
        text_parts = [
            block["text"]
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        state["response"] = " ".join(text_parts)
    else:
        state["response"] = str(response.content)

    return state


# ── Node: save memory ─────────────────────────────────────────────────────────
def write_memory_node(state: CitizenState) -> CitizenState:
    actor_id   = state.get("actor_id", "anonymous")
    session_id = state.get("session_id", "default-session")
    save_memory_event(
        actor_id=actor_id,
        session_id=session_id,
        payload={
            "user_query":          state["query"],
            "assistant_response":  state["response"],
        },
    )
    return state


# ── Routing ───────────────────────────────────────────────────────────────────
def route_after_agent(state: CitizenState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "write_memory"


# ── Graph ─────────────────────────────────────────────────────────────────────
builder = StateGraph(CitizenState)

builder.add_node("memory",       memory_node)
builder.add_node("agent",        agent_node)       # ← kb_node removed
builder.add_node("tools",        tool_node)
builder.add_node("write_memory", write_memory_node)

builder.add_edge(START, "memory")
builder.add_edge("memory", "agent")               # ← memory → agent directly

builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools":        "tools",
        "write_memory": "write_memory",
    },
)

builder.add_edge("tools", "agent")   # loop back so LLM processes tool result
builder.add_edge("write_memory", END)

graph = builder.compile(checkpointer=checkpointer)
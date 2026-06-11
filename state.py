from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class CitizenState(TypedDict):
    messages:       Annotated[list, add_messages]  # full conversation history
    query:          str                             # current user query (plain string)
    memory_context: str                             # retrieved past memories
    kb_context:     str                             # retrieved knowledge base content
    response:       str                             # final assistant response text
    actor_id:       str                             # stable user identifier
    session_id:     str                             # current session / thread ID

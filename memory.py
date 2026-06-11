import os
import uuid
import logging
from datetime import datetime, timezone
import boto3
logger = logging.getLogger(__name__)

MEMORY_ID = os.getenv("MEMORY_ID")
REGION    = os.getenv("AWS_REGION", "us-east-1")

_memory_client = None

def _get_client():
    global _memory_client
    if _memory_client is None:
        _memory_client = boto3.client(
            "bedrock-agentcore",
            region_name=REGION,
        )
    return _memory_client


def save_memory_event(actor_id: str, session_id: str, payload: dict) -> None:
    """
    Save a conversation turn to Bedrock AgentCore Memory.
    Uses create_event() with correct conversational payload structure.
    """
    if not MEMORY_ID:
        logger.warning("MEMORY_ID not set — skipping memory save.")
        return
    try:
        user_query = payload.get("user_query", "")
        assistant_response = payload.get("assistant_response", "")

        # Each event has a payload list of conversational turns
        # role must be: USER | ASSISTANT | TOOL | OTHER
        _get_client().create_event(
            memoryId=MEMORY_ID,
            actorId=actor_id,
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=[
                {
                    "conversational": {
                        "content": {"text": user_query},
                        "role": "USER"
                    }
                },
                {
                    "conversational": {
                        "content": {"text": assistant_response},
                        "role": "ASSISTANT"
                    }
                },
            ],
            clientToken=str(uuid.uuid4()),
        )
        logger.info(f"Memory event saved — actor={actor_id} session={session_id}")
    except Exception as e:
        logger.error(f"Memory save failed: {e}")


def retrieve_memories(actor_id: str, query: str) -> str:
    """
    Retrieve relevant past memories for a user.
    Uses retrieve_memory_records() with correct searchCriteria structure.
    Note: actorId is NOT a param here — filtering is via namespace or searchCriteria.
    """
    if not MEMORY_ID:
        return ""
    try:
        response = _get_client().retrieve_memory_records(
            memoryId=MEMORY_ID,
            namespace=f"actors/{actor_id}/",   # namespace scopes results to this actor
            searchCriteria={
                "searchQuery": query,
                "topK": 5,
            },
        )
        records = response.get("memoryRecordSummaries", [])
        if not records:
            return ""
        lines = [
            r.get("content", {}).get("text", "")
            for r in records
            if r.get("content", {}).get("text")
        ]
        return "\n".join(lines)
    except Exception as e:
        logger.error(f"Memory retrieval failed: {e}")
        return ""
# import os
# import uuid
# import boto3
# import logging

# logger = logging.getLogger(__name__)

# # Bedrock AgentCore Memory client
# # The service endpoint is "bedrock-agentcore" (not "bedrock-agentcore-memory")
# memory_client = boto3.client(
#     "bedrock-agentcore",                    # ← correct service name
#     region_name=os.getenv("AWS_REGION", "us-east-1"),
# )

# MEMORY_ID = os.getenv("MEMORY_ID")


# def save_memory_event(
#     actor_id: str,
#     session_id: str,
#     payload: dict,
# ) -> None:
#     """
#     Persist a conversation event to Bedrock AgentCore Memory.

#     Args:
#         actor_id:   Stable user identifier (e.g. "user123").
#         session_id: Current chat session ID.
#         payload:    Dict with keys user_query and assistant_response.
#     """
#     if not MEMORY_ID:
#         logger.warning("MEMORY_ID not set — skipping memory save.")
#         return

#     try:
#         memory_client.create_memory_record(   # ← correct method name
#             memoryId=MEMORY_ID,
#             actorId=actor_id,
#             sessionId=session_id,
#             content={                          # ← content wrapper required
#                 "text": str(payload)
#             },
#             clientToken=str(uuid.uuid4()),
#         )
#     except Exception as e:
#         # Memory failures should never crash the main agent
#         logger.error(f"Memory save failed: {e}")


# def retrieve_memories(actor_id: str, query: str) -> str:
#     """
#     Retrieve relevant memories for a user from Bedrock AgentCore Memory.

#     Args:
#         actor_id: Stable user identifier.
#         query:    The current user query (used for semantic search).

#     Returns:
#         A plain string summary of relevant past memories,
#         or an empty string if none are found.
#     """
#     if not MEMORY_ID:
#         return ""

#     try:
#         response = memory_client.retrieve_memory_records(  # ← correct method name
#             memoryId=MEMORY_ID,
#             actorId=actor_id,
#             searchQuery=query,                             # ← correct param name
#             maxResults=5,
#         )

#         records = response.get("memoryRecords", [])
#         if not records:
#             return ""

#         lines = [
#             record.get("content", {}).get("text", "")
#             for record in records
#         ]
#         return "\n".join(filter(None, lines))

#     except Exception as e:
#         logger.error(f"Memory retrieval failed: {e}")
#         return ""

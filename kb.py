import os
import logging
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

KB_ID  = os.getenv("KNOWLEDGE_BASE_ID")
REGION = os.getenv("AWS_REGION", "us-east-1")

# Lazy client — only created when first needed, not at import time
_kb_client = None

def _get_client():
    """Return a cached boto3 client, creating it on first call only."""
    global _kb_client
    if _kb_client is None:
        import boto3
        _kb_client = boto3.client(
            "bedrock-agent-runtime",
            region_name=REGION,
        )
    return _kb_client


def retrieve_kb(query: str) -> str:
    """
    Plain function used by kb_node inside graph.py.
    Returns top-5 chunks from the Knowledge Base joined by newlines.
    """
    if not KB_ID:
        logger.warning("KNOWLEDGE_BASE_ID not set — skipping KB retrieval.")
        return "Knowledge base not configured."
    try:
        response = _get_client().retrieve(
            knowledgeBaseId=KB_ID,
            retrievalQuery={"text": query},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": 5}
            },
        )
        chunks = [
            item["content"]["text"]
            for item in response.get("retrievalResults", [])
        ]
        return "\n\n".join(chunks[:5]) if chunks else "No relevant information found."
    except Exception as e:
        logger.error(f"KB retrieval failed: {e}")
        return "Knowledge base retrieval failed."


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the government knowledge base for scheme details,
    eligibility criteria, application procedures, and public information.
    """
    return retrieve_kb(query)


# import os
# import boto3
# from langchain_core.tools import tool  # ← was missing entirely

# kb_client = boto3.client(
#     "bedrock-agent-runtime",
#     region_name=os.getenv("AWS_REGION", "us-east-1"),
# )

# KB_ID = os.getenv("KNOWLEDGE_BASE_ID")


# # Plain function used by kb_node inside graph.py
# def retrieve_kb(query: str) -> str:
#     """
#     Retrieve relevant content from the Bedrock Knowledge Base.
#     Returns a plain string with the top-5 chunks joined by newlines.
#     Called directly by graph.py kb_node (not as an LLM tool).
#     """
#     if not KB_ID:
#         return "Knowledge base ID not configured."

#     try:
#         response = kb_client.retrieve(
#             knowledgeBaseId=KB_ID,
#             retrievalQuery={"text": query},
#             retrievalConfiguration={
#                 "vectorSearchConfiguration": {
#                     "numberOfResults": 5
#                 }
#             },
#         )

#         chunks = [
#             item["content"]["text"]
#             for item in response.get("retrievalResults", [])
#         ]

#         return "\n\n".join(chunks[:5]) if chunks else "No relevant information found."

#     except Exception as e:
#         return f"Knowledge base retrieval failed: {str(e)}"


# # LangChain tool version — bind this to the LLM if you want the
# # agent to call it directly via tool_use (optional but useful)
# @tool
# def search_knowledge_base(query: str) -> str:
#     """
#     Search the government knowledge base for scheme details,
#     eligibility criteria, application procedures, and public information.

#     Args:
#         query: The question or topic to search for.

#     Returns:
#         Relevant text excerpts from official government documents.
#     """
#     return retrieve_kb(query)

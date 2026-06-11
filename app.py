import os
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Load .env FIRST before any other imports read os.environ
from dotenv import load_dotenv
load_dotenv()
logger.info("✓ .env loaded")
from bedrock_agentcore import BedrockAgentCoreApp
from langchain_core.messages import HumanMessage

logger.info("Importing graph (this compiles LangGraph)...")
from graph import graph
logger.info("✓ Graph ready")

app = BedrockAgentCoreApp()


@app.entrypoint
async def invoke(payload: dict) -> dict:
    query      = payload.get("prompt", "")
    session_id = payload.get("session_id", "default-session")
    user_id    = payload.get("user_id",    "anonymous")

    if not query:
        return {"response": "No prompt received.", "session_id": session_id}

    logger.info(f"Query from user={user_id} session={session_id}: {query[:60]}")

    config = {"configurable": {"thread_id": session_id}}

    result = graph.invoke(
        {
            "messages":       [HumanMessage(content=query)],
            "query":          query,
            "memory_context": "",
            "kb_context":     "",
            "response":       "",
            "actor_id":       user_id,
            "session_id":     session_id,
        },
        config=config,
    )

    response = result.get("response", "")
    logger.info(f"Response preview: {response[:80]}")
    return {"response": response, "session_id": session_id}


if __name__ == "__main__":
    logger.info("Starting BedrockAgentCoreApp...")
    app.run()
    # result = graph.invoke(
    #     {
    #         "messages": [],
    #         "query": "How do I update Aadhaar?",
    #         "memory_context": "",
    #         "kb_context": "",
    #         "response": "",
    #         "actor_id": "user123",
    #         "session_id": "session1"
    #     },
    #     config={
    #         "configurable": {
    #             "thread_id": "session1"
    #         }
    #     }
    # )

    # print(result)

# from bedrock_agentcore import BedrockAgentCoreApp
# from langchain_core.messages import HumanMessage   # ← was missing
# from graph import graph

# app = BedrockAgentCoreApp()


# @app.entrypoint
# async def invoke(payload: dict) -> dict:
#     """
#     Main entrypoint for Bedrock AgentCore.

#     Expected payload keys:
#         prompt     (str)  - the user's message (required)
#         session_id (str)  - conversation thread ID (optional)
#         user_id    (str)  - stable user identifier (optional)
#     """
#     query      = payload.get("prompt", "")
#     session_id = payload.get("session_id", "default-session")
#     user_id    = payload.get("user_id",    "anonymous")

#     if not query:
#         return {"response": "No prompt received.", "session_id": session_id}

#     config = {
#         "configurable": {
#             "thread_id": session_id,   # ← LangGraph uses thread_id for checkpointing
#         }
#     }

#     result = graph.invoke(
#         {
#             # messages must be a list of LangChain message objects, not raw dicts
#             "messages":      [HumanMessage(content=query)],   # ← was raw dict before
#             "query":         query,
#             "memory_context": "",
#             "kb_context":    "",
#             "response":      "",
#             # Pass user identity into state so nodes can use it
#             "actor_id":      user_id,                          # ← was hardcoded "user123"
#             "session_id":    session_id,                       # ← was hardcoded "session1"
#         },
#         config=config,
#     )

#     return {
#         "response":   result.get("response", ""),
#         "session_id": session_id,
#     }


# if __name__ == "__main__":
#     app.run()

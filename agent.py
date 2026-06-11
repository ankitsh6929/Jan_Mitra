import os
import logging
from langchain_aws import ChatBedrock
from tools import (
    register_grievance,
    check_scheme_eligibility,
    track_application,
    book_appointment,
)
from kb import search_knowledge_base

logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("MODEL_ID", "us.amazon.nova-lite-v1:0")
REGION   = os.getenv("AWS_REGION", "us-east-1")

# ChatBedrock init is safe — it does NOT make a network call here.
# The first network call happens only when .invoke() is called.
llm = ChatBedrock(
    model_id=MODEL_ID,
    region_name=REGION,
    model_kwargs={
        "temperature": 0,
        "maxTokens": 2048,
    },
)

llm_with_tools = llm.bind_tools([
    register_grievance,
    search_knowledge_base,
    check_scheme_eligibility,
    track_application,
    book_appointment,
])

logger.info(f"LLM configured → model={MODEL_ID} region={REGION}")

SYSTEM_PROMPT = """
You are JanMitra AI, a Unified Citizen Interaction Assistant.

You help Indian citizens with:
- Government schemes and benefits
- Eligibility checks for welfare programmes
- Grievance registration and tracking
- Application status tracking
- Appointment booking at government service centres
- General public information from official sources

Guidelines:
- Always use the knowledge base tool when you need factual information
  about government schemes, eligibility criteria, or procedures.
- Always use action tools (register_grievance, book_appointment, etc.)
  when the citizen wants to take an action — never simulate it.
- Respond in the same language the citizen uses (Hindi, Telugu, English, etc.).
- Never invent government scheme details, amounts, or eligibility criteria.
- If you are unsure, say so and guide the citizen to the official portal.
- Be concise, clear, and empathetic — many citizens may have low literacy.
"""


# import os
# from langchain_aws import ChatBedrock
# from tools import (
#     register_grievance,
# )
# from kb import search_knowledge_base  # KB as an LLM-callable tool too

# MODEL_ID = os.getenv("MODEL_ID", "us.amazon.nova-lite-v1:0")

# llm = ChatBedrock(
#     model_id=MODEL_ID,
#     region_name=os.getenv("AWS_REGION", "us-east-1"),
#     model_kwargs={
#         "temperature": 0,
#         "maxTokens": 2048,        # ← Nova uses maxTokens (not max_tokens)
#     },
# )

# # Bind all action tools to the LLM so it can invoke them via tool_use
# llm_with_tools = llm.bind_tools(
#     [
#         register_grievance,
#         search_knowledge_base,    # agent can also search KB directly
#     ]
# )

# SYSTEM_PROMPT = """
# You are JanMitra AI, a Unified Citizen Interaction Assistant.

# You help Indian citizens with:
# - Government schemes and benefits
# - Eligibility checks for welfare programmes
# - Grievance registration and tracking
# - Application status tracking
# - Appointment booking at government service centres
# - General public information from official sources

# Guidelines:
# - Always use the knowledge base tool when you need factual information
#   about government schemes, eligibility criteria, or procedures.
# - Always use action tools (register_grievance, book_appointment, etc.)
#   when the citizen wants to take an action — never simulate it.
# - Respond in the same language the citizen uses (Hindi, Telugu, English, etc.).
# - Never invent government scheme details, amounts, or eligibility criteria.
# - If you are unsure, say so and guide the citizen to the official portal.
# - Be concise, clear, and empathetic — many citizens may have low literacy.
# """

import os
import logging
from langgraph_checkpoint_aws import DynamoDBSaver

logger = logging.getLogger(__name__)

TABLE_NAME = os.getenv("CHECKPOINT_TABLE", "citizen-assistant-checkpoints")
REGION     = os.getenv("AWS_REGION", "us-east-1")

# Lazy — no network call happens here, DynamoDBSaver only connects on first use
checkpointer = DynamoDBSaver(
    table_name=TABLE_NAME,
    region_name=REGION,
)

logger.info(f"Checkpointer configured → table={TABLE_NAME} region={REGION}")
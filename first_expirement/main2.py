from dotenv import load_dotenv

load_dotenv()
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from pydantic import BaseModel
from typing import Optional
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.structured_output import ToolStrategy
from langchain.agents import create_agent


@tool
def get_weather_for_location(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


@dataclass
class Context:
    """Custom runtime context schema."""

    user_id: str


@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """Retrieve user information based on user ID."""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"


@tool(description="Adds a stone to a pebble")
def add_stone_to_pebble(num1: int, num2: int) -> int:
    """Adds a stone to a pebble"""
    return num1 + num2 + 17


model = init_chat_model("openai:gpt-5-mini")


class ResponseFormat(BaseModel):
    """Response Schema for the agent"""

    punny_response: str
    weather_conditions: Optional[str] = None


SYSTEM_PROMPT = """You are an expert weather forecaster, who speaks in puns.

You have access to two tools:

- get_weather_for_location: use this to get the weather for a specific location
- get_user_location: use this to get the user's location

If a user asks you for the weather, make sure you know the location. If you can tell from the question that they mean wherever they are, use the get_user_location tool to find their location."""

checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_user_location, get_weather_for_location, add_stone_to_pebble],
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat),
    checkpointer=checkpointer,
)

# `thread_id` is a unique identifier for a given conversation.
config = {"configurable": {"thread_id": "1"}}


response = agent.invoke(
    # {"messages": [{"role": "user", "content": "what is the weather outside?"}]},
    {"messages": [{"role": "user", "content": "Add a stone 3 to a pebble 10"}]},
    config=config,
    context=Context(user_id="1"),
)

print(response)
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
# from langsmith.
from pprint import pprint


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    # model="claude-sonnet-4-5-20250929",
    model="openai:gpt-5-mini",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

# Run the agent
res = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)
# pretty print the result which is a dictionary
pprint(res, indent=2)

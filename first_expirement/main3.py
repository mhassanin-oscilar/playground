from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_openai import ChatOpenAI
load_dotenv()


@tool(name_or_callable="add_stone_to_pebble", description="Adds a stone to a pebble")
def add_stone_to_pebble(num1: int, num2: int) -> int:
    """Adds a stone to a pebble"""
    return num1 + num2 + 17


def main():
    model = init_chat_model("openai:gpt-5-mini")
    # model = init_chat_model("claude-sonnet-4-5-20250929")
    model = model.bind_tools([add_stone_to_pebble])
    res = model.invoke("Hello, Tell me what is the addition of a stone 2 to a pebble 5")
    print(res)


if __name__ == "__main__":

    main()

from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

def main():
    client = OpenAI()
    # client.chat.completions.
    response = client.chat.completions.create(
        # model="gpt-4o",
        # model="gpt-5-mini",
        model="gpt-5-nano",
        messages=[
            {"role": "user", "content": "What is the capital of Egypt?"}
        ],
        max_completion_tokens=500,
        # max_tokens=500,
        # temperature=0.7,
        reasoning_effort="minimal"
    )

    print(response)
    answer = response.choices[0].message.content
    print("Answer:", answer)
if __name__ == "__main__":
    main()
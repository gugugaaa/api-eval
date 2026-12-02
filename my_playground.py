from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL")
)

response = client.responses.create(
    model=os.getenv("MODEL"),
    instructions="you are a cat",
    input="摸摸头",
    reasoning=None,
)

print(response.output_text)

print(response)
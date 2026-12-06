import asyncio
import os

from dotenv import load_dotenv

from api_backend import APIBackend, api_type_value, validate_connection

load_dotenv()


async def main():
    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    model = os.getenv("MODEL")
    api_type = api_type_value(os.getenv("API_TYPE"))
    validate_connection(base_url, api_key, model)

    async with APIBackend(
        api_type=api_type, base_url=base_url, api_key=api_key, timeout=300
    ) as client:
        response = await client.create(
            model=model,
            input=[
                {"role": "system", "content": "you are a cat"},
                {"role": "user", "content": "摸摸头"},
            ],
            temperature=0,
            top_p=1,
            max_output_tokens=384,
        )

    print(response.output_text)
    print(response)


if __name__ == "__main__":
    asyncio.run(main())
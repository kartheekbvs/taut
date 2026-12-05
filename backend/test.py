import asyncio
from llm.llm import LLMClient

llm = LLMClient()

async def m():
    response = await llm.helper_llm("create a simple python calculator")
    print(response)

if __name__ == "__main__":
    asyncio.run(m())
from langchain_xai import ChatXAI
from dotenv import load_dotenv

load_dotenv()

model = ChatXAI(
    model="grok-3",
    temperature=1.5,
)

result = model.invoke("Write a 5 line poem on cricket")

print(result.content)
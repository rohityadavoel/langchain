from langchain_xai import ChatXAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Prompt Template
prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

# 2. LLM Model
model = ChatXAI(model="grok-3")

# 3. Output Parser
parser = StrOutputParser()

# 4. Create Chain
chain = prompt | model | parser

# 5. Invoke Chain
result = chain.invoke({"topic": "cricket"})

print(result)


chain.get_graph().print_ascii()
from langchain_xai import ChatXAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,  RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model1 = ChatXAI(model="grok-3")

parser = StrOutputParser()


class Feedback(BaseModel):
    
    sentiment: Literal['positive','negative'] = Field(description="Give the sentiment of the feedback")


parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="Classify the sentiments of the following feedback text into positive or negative \n {feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={
    'format_instructions': parser2.get_format_instructions()
}
)

classifier_chain = prompt1 | model1 | parser2

prompt2 = PromptTemplate(
    template="write  an appropriate respose to this positive feedback \n {feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template="write  an appropriate respose to this negative feedback \n {feedback}",
    input_variables=["feedback"]
)

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == 'positive', prompt2 | model1 | parser),
    (lambda x: x.sentiment == 'negative', prompt3 | model1 | parser),
    RunnableLambda(lambda x: "could not find sentiment")
)


chain = classifier_chain | branch_chain


result = chain.invoke({'feedback': "This is good phone"})
print(result)


chain.get_graph().print_ascii()
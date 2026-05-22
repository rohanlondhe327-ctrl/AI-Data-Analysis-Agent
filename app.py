import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_experimental.agents import create_pandas_dataframe_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain.tools import tool
from pydantic import BaseModel,Field
from typing import Optional


load_dotenv()
groq_api = os.getenv("GROK_API_KEY")

LLM = ChatGroq(
    model = "llama-3.3-70b-versatile",
    temperature=0,
    api_key=grok_api
)

df = pd.read_csv("bank_loan.csv")


plt.rcParams["figure.figsize"] = (8,5)

#Agent Creating
pandas_agent = create_pandas_dataframe_agent(
    LLM, df, verbose=True,allow_dangerous_code=True)

class AgentResponse(BaseModel):
    answer:str = Field(description="Natural Language answer to the user questions")
    generate_graph:bool = Field(description=" Set True only if you want to generate graph for the user question, otherwise set it False")
    graph_type:Optional[str]= Field(None,description=(
            "Type of graph to generate. Must be set if generate_graph is True. "
            "If the user requested a specific graph type but it is not suitable for the data, "
            "do not skip choose the most appropriate type that best represents the data "
            "and provides useful insights. Inform the user in the answer field what was plotted and why."
        )
    )   

model_with_structure = LLM.with_structured_output(AgentResponse)



@tool
def dataframe_analyzer(query:str)-> str:
    """Analyze the bank loan dataframe to answer questions or generate plots.
    The input parameter must be a single plain text string question."""
    response = pandas_agent.invoke({"input":query})
    return response["output"]

system_instructions =(
    "You are a helpful data analyst agent supervisor. Your only job is to pass user data requests "
    "to the 'dataframe_analyzer' tool.\n\n"
    "CRITICAL RULES:\n"
    "1. Format your tool call output as a clean JSON object using exactly this structure:\n"
    "   {\"name\": \"dataframe_analyzer\", \"args\": {\"query\": \"user query here\"}}\n"
    "2. Once the tool returns a message starting with 'SUCCESS', you have finished your job. "
    "   Do NOT call the tool again. Immediately provide a short final response to the user "
    "   stating that the chart has been generated."
)

shared_memory = InMemorySaver()

agent = create_agent(
    model= LLM,
    tools=[dataframe_analyzer],
    system_prompt=SystemMessage(content=system_instructions),
    checkpointer=shared_memory,
    middleware=[
        SummarizationMiddleware(
            model = LLM,
            trigger=("messages",10),
            keep=("messages",4)
        )
    ]
)

config = {"configurable":{"thread_id":"Rohan123"}}

def run_agent(query: str):
    structured: AgentResponse = model_with_structure.invoke(query)
    print("Answer:", structured.answer)

    if structured.generate_graph:
        graph_query = f"Plot a {structured.graph_type} chart for: {query}"
        pandas_agent.invoke({"input": graph_query})
        plt.show()


    








response = agent.run("What is the average loan amount for each loan status?")
print(response)
plt.show()


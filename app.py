import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_experimental.agents import create_pandas_dataframe_agent

load_dotenv()
groq_api = os.getenv("GROK_API_KEY")

llm = ChatGroq(
    model = "llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=groq_api
)

df = pd.read_csv("bank_loan.csv")
print(df.head())
print(df.tail())

#Agent Creating
agent = create_pandas_dataframe_agent(
    llm, df, verbose=True,allow_dangerous_code=True)


response = agent.run("What is the average loan amount for each loan status?")
print(response)
plt.show()


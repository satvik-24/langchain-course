from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch #package from tavily dev


tavily=TavilyClient()

"""   #custom tool with @tool decorator
def search(query:str) -> str:
   '' tool that searches the web for information
    Args:
        query: the query to search for
    Returns:
        the search results
    ''
    print(f"Searching the web for {query}")
  return tavily.search(query=query)
"""
class Source(BaseModel):
    """Schema for the source used by agent"""
    url:str=Field(description="The url of the source")

class AgentResponse(BaseModel):
    """Schema for the response used by agent with answer and sources"""
    sources:List[Source]=Field(default_factory=list,description="list of the sources used to generate the response")
    answer:str=Field(description="The answer to the query")


def main():
    print("Hello from langchain-course!")
    llm=ChatOllama(model="gemma4:e4b")
    #tools=[search]
    tools=[TavilySearch()]
    agent=create_agent(llm,tools=tools,response_format=AgentResponse)
    result=agent.invoke({"messages":[HumanMessage(content="search for 1 job postings for AI engineer in india on linkedin and list their details?")]})
    print(result["messages"][-1].content)

    for message in result["messages"]:
        if message.type == "tool":
            print(message.content)


if __name__ == "__main__":
    main()

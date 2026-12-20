from dotenv import load_dotenv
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

def main():
    print("Hello from langchain-course!")
    llm=ChatOllama(model="gemma4:e2b")
    #tools=[search]
    tools=[TavilySearch()]
    agent=create_agent(llm,tools=tools)
    result=agent.invoke({"messages":[HumanMessage(content="search for 3 job postings for AI engineer in india on linkedin and list their details?")]})
    print(result["messages"][-1].content)

    for message in result["messages"]:
        if message.type == "tool":
            print(message.content)


if __name__ == "__main__":
    main()

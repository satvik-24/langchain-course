from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    print("Hello from langchain-course!")
    info = """Elon Musk is a business magnate and entrepreneur who leads Tesla and SpaceX. He co-founded PayPal, founded SpaceX, helped build Tesla, and later acquired Twitter, rebranding it as X. He also founded or co-founded ventures including Neuralink, the Boring Company, xAI, and OpenAI. His companies have influenced electric vehicles, commercial spaceflight, artificial intelligence, and social media, while his management style and public statements have drawn criticism."""
    summary_template = """ given the information {info} about a person i want you to create
    1. a short summary
    2. 2-3 interesting facts about them
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["info"],
        template=summary_template
    )

    #llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    llm=ChatOllama(temperature=0,model="gemma4:e2b")
    chain = summary_prompt_template | llm
    result = chain.invoke(input={"info": info})
    print(result.text)

if __name__ == "__main__":
    main()

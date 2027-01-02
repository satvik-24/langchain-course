from operator import itemgetter
import os
from dotenv import load_dotenv

load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


print("intializing components")

embeddings = OllamaEmbeddings(model="qwen3-embedding:4b")
llm=ChatOllama(model="gemma4:e4b")

vectorstore= PineconeVectorStore(index_name=os.environ["INDEX_NAME"], embedding=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the following question based only on the provided context:
    
    {context}

    
    Question: {question}
    """
)

def format_docs(docs):
    """Format retrived documents to a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

def retrival_chain_without_lcel(query:str):
    """manual Retrieval chain without LCEL"""
    docs = retriever.invoke(query)
    context = format_docs(docs)
    prompt = prompt_template.format_messages(context=context, question=query)
    response = llm.invoke(prompt)
    return response.content


def retrival_chain_with_lcel():
    """Retrieval chain with LCEL will return a chain which we can invoke"""
    retrival_chain=(
        RunnablePassthrough.assign(
            context=itemgetter("question")|retriever|format_docs
        )
        |prompt_template
        |llm
        |StrOutputParser()
    )
    return retrival_chain
    

if __name__ == "__main__":
    query="what is pinecone in machine learning"
    msg=HumanMessage(content=query)

   # print("raw invoke wihtout RAG")
   # result_raw=llm.invoke([msg])
   # print(result_raw.content)
      
    print("="*50)
    print("RAG invoke")
    #result_rag=retrival_chain_without_lcel(query)
    chain=retrival_chain_with_lcel()
    result_rag=chain.invoke({"question":query})
    print(result_rag)



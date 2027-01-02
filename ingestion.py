import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
load_dotenv()

if __name__ == "__main__":
    print("ingestion started")
    loader = UnstructuredLoader(file_path="mediumblog.txt",
    chunking_strategy="basic",max_characters=1000)

    documents = loader.load()
    print("spliting")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Number of document chunks: {len(texts)}")

    embedding = OllamaEmbeddings(model="qwen3-embedding:4b")
    print("ingesting")
    PineconeVectorStore.from_documents(
        texts,embedding,index_name=os.environ["INDEX_NAME"]
    )


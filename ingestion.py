import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from pinecone import Pinecone,ServerlessSpec
load_dotenv()

if __name__ == "__main__":

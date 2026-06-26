import os
from dotenv import load_dotenv

from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_google_genai import GoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

print("Initiallizing components...")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview",output_dimensionality=1536)
# llm=GoogleGenerativeAI(model="gemini-3.5-flash")
llm=ChatGroq(model="llama-3.3-70b-versatile",temperature=0)

vectorstore = PineconeVectorStore(
    index_name = os.environ['INDEX_NAME'],embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based on only the following context:
    
    {context}

    Question:{question}

    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query:str):
    """
    Simple Retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.
    """
    docs = retriever.invoke(query)
    context = format_docs(docs)

    messages = prompt_template.format_messages(context = context, question = query)
    response = llm.invoke(messages)

    return response.content

def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question":"..."}
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser() 
    )
    return retrieval_chain

if __name__ == "__main__":
    print("Retrieving...")

    #Query
    query = "what is pinecone in machine learning"

    #--- OPTION 0: Raw invocation without RAG --- 
    print("\n"+"="*70)
    print("Implementation 0:Raw LLM Invocation (NO RAG)")
    print("="*70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    #--- OPTION 1: Implementation wihtout LCEL --- 
    print("\n"+"="*70)
    print("Implementation 1: Without LCEL")
    print("="*70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)
    
    #--- OPTION 2: Implementation with LCEL --- 
    print("\n"+"="*70)
    print("Implementation 2: With LCEL")
    print("="*70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result = chain_with_lcel.invoke({"question":query})
    print(result)
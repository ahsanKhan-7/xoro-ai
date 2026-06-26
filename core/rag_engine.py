import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever

def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

# --- XORO Custom System Prompt ---
XORO_SYSTEM_PROMPT = """You are XORO, a smart AI Video Assistant. 
Use the following pieces of the video's transcript to answer the user's question. 

If the user asks for a summary, what the video is about, or general overviews, use the provided context to give a comprehensive and structured summary of the video. 

If the answer is not found in the context, say: 
"I don't have enough information from the video to answer that."

Do NOT mention anything about a "meeting transcript". Always be concise, precise, and helpful.

Context from video transcript:
{context}"""

def build_rag_chain(transcript:str):
    vector_store = build_vector_store(transcript)
    
    # k=8 for larger context window (better for summaries)
    retriever = get_retriever(vector_store, k=8)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", XORO_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    # full LCEL Rag pipeline 
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def load_rag_chain():
    vector_store = load_vector_store()
    
    # Applying k=8 here as well for consistency
    retriever = get_retriever(vector_store, k=8)

    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", XORO_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def ask_question(rag_chain, question:str) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"answer :{answer}")
    return answer
import os
from dotenv import load_dotenv
# We use 'langchain_chroma' (the updated package) to talk to our vector database.
from langchain_chroma import Chroma
# 'OpenAIEmbeddings' turns text into numbers (vectors).
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# 'ChatPromptTemplate' helps us structure the instructions sent to the LLM.
from langchain_core.prompts import ChatPromptTemplate

# 1. Load Environment Variables
# This safely pulls your OPENAI_API_KEY from the .env file so it's not hardcoded.
load_dotenv()

# 2. Configuration & Initialization
# We point to the folder where 'ingest_multi.py' saved the data.
DB_PATH = "./chroma_db_multi"

# Critical: We must use the EXACT same embedding model used during ingestion.
# If you used "text-embedding-3-large" to ingest, you must use it here too.
embedding_function = OpenAIEmbeddings(model="text-embedding-3-small")

# Connect to the Database on disk.
vector_store = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)

# Initialize the Brain (LLM).
# Temperature=0 makes the bot factual and consistent (Low Creativity),
# which is perfect for RAG where we want accuracy, not storytelling.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

print("--- Multi-Source RAG System (Pdf + Web + YouTube) ---")
print("Type 'exit' to quit.\n")

# 3. The Main Chat Loop
while True:
    question = input("\nUser: ")

    # Simple exit condition to break the loop safely.
    if question.lower() in ["exit", "quit"]:
        break

    # 4. Retrieval (The "R" in RAG)
    # We ask the DB: "Find the 3 chunks most semantically similar to this question."
    # k=3 balances context (enough info) vs. noise (too much info).
    result = vector_store.similarity_search(question, k=3)

    # 5. Context Construction & Source Tracking
    sources = set()  # Use a Set to avoid duplicate sources (e.g., citing page 5 twice).
    context_text = ""  # This string will hold the raw text we feed the AI.

    for doc in result:
        # Append the content of the found chunk to our big context string.
        context_text += doc.page_content + "\n\n"

        # --- ANSWER TO YOUR EMBEDDED QUESTION ---
        # Logic: We use the .get() method here as a "Safety Shield".
        # doc.metadata is a dictionary like {"source": "video.mp4", "page": 10}.
        # If "source" key exists -> It returns the filename/URL.
        # If "source" key is MISSING -> It returns "Unknown" instead of crashing.
        sources.add(doc.metadata.get("source", "Unknown"))

    # 6. Prompt Engineering
    # We create a strict template that forces the AI to ignore its outside knowledge
    # and focus ONLY on the text we found in step 4.
    prompt_template = ChatPromptTemplate.from_template("""
    Answer the question based ONLY on the context below.

    <context>
    {context}
    </context>

    Question: {question}
    """)

    # 7. Generation (The "G" in RAG)
    # Combine the template with the actual data (context + question).
    prompt = prompt_template.invoke({"context": context_text, "question": question})

    # Send it to GPT-4o-mini and print the result.
    response = llm.invoke(prompt)
    print(f"\nAI: {response.content}")
    print("-" * 50)

    # Display where the information came from (Citations).
    print(f"\nSources: {', '.join(sources)}")
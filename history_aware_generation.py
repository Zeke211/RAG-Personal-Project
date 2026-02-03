from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage,AIMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# load environment variables from .env file
load_dotenv()

# connect to the persistent ChromaDB vector store
persistent_directory = "db/chroma_db"
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)

# set up AI model
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# store conversation history
conversation_history = []
MAX_HISTORY_MESSAGES = 6

def ask_question(user_query):
    print(f"\n --- You asked: {user_query} --- \n")

    # Make question clear using conversation history
    # check if conversation history is empty or not
    if conversation_history:
        # Ask AI to make the question standalone
        messages = [
            SystemMessage(content="Given the conversation history, rephrase the following question to be standalone and clear. Return only the standalone question."),
            *conversation_history,
            HumanMessage(content=f"New question: {user_query}")
        ]

        result = llm.invoke(messages)
        search_query = result.content.strip()
        print(f"Searching for: {search_query}\n")
    else:
        # if conversation history is empty, use the user query as is
        search_query = user_query

    # Retrieve relevant documents from vector store
    # return top 3 closest document matches to the search query based on vector similarity
    retriever = db.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(search_query)
    print(f"Found {len(relevant_docs)} relevant documents.\n")
    for i, doc in enumerate(relevant_docs):
        # print first 2 lines of each document with source file
        source = doc.metadata.get("source", "unknown")
        lines = doc.page_content.strip().split("\n")[:2]
        preview = '\n'.join(lines)
        print(f"Document {i+1} from {source} preview:\n{preview}\n---\n")

    # Create final prompt
    docs_block = "\n".join([doc.page_content for doc in relevant_docs])
    combined_context = (
        f"Based on the following documents, please answer the question: {search_query}\n\n"
        "Documents:\n"
        f"{docs_block}\n\n"
        "Please provide a clear, helpful answer using only the information from these documents. "
        "If the information is not available, respond with \"I don't know.\""
    )

    # Limit history to avoid unbounded prompt growth
    # this returns a new list containing the last MAX_HISTORY_MESSAGES elements of the conversation_history list
    # if it is 6, it will start from the last 6 element to the end of the list since no end index is provided in the slice
    recent_history = conversation_history[-MAX_HISTORY_MESSAGES:]

    # *means take the conversation_history list and insert each element into the list
    messages = [
        SystemMessage(content="You are a helpful assistant that provides answers based on provided documents and conversation history."),
        *recent_history,
        HumanMessage(content=combined_context)
    ]

    result = llm.invoke(messages)
    answer = result.content

    # remember this conversation
    conversation_history.append(HumanMessage(content=user_query))
    conversation_history.append(AIMessage(content=answer))

    print(f"--- AI Answer: ---\n{answer}\n")
    return answer

# Simple chat loop
def start_chat():
    print("You can start asking questions (type 'exit' to quit):")
    while True:
        question = input("Your question: ")
        if question.lower() == 'exit':
            print("Exiting chat.")
            break
        ask_question(question)

if __name__ == "__main__":
    start_chat()

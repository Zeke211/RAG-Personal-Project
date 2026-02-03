import os
import shutil # use to clear database directory if needed


# these files will help to read text files, ppts, docs etc from a particular directory
from langchain_community.document_loaders import TextLoader, DirectoryLoader
# this is to chunk the text up
from langchain_text_splitters import CharacterTextSplitter
#These are the embedding models, Hugging face is local and free, open ai is paid
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# this is the vector database ChromaDB -> can be hosted locally
from langchain_chroma import Chroma
# this is to load all environment variables
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

persistent_directory = "db/chroma_db"

# load embeddings and user store
# need to use the same embedding model as used during ingestion
# embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# use OpenAI embeddings
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# recreate vector store
# this is using cosine distance so the smaller the value the more similar the documents
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

query = "In what year did Tesla begin production of the Roadster?"

# this retriever will fetch top 3 similar documents from the vector store
retriever = db.as_retriever(search_kwargs=({"k": 3}))

# adding a similarity score threshold to the retriever
# this will only return documents with a similarity score above the threshold
# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={"k": 5, "score_threshold": 0.3}
# )

# the relevant docs are purely from the embedded vector store and not the LLM
# k refers to the number of similar documents to return
relevant_docs = db.similarity_search_with_score(query, k=10)

print(f"User Query: {query}\n")
for i, (doc, score) in enumerate(relevant_docs):
    source = doc.metadata.get("source", "unknown")
    print(f"Document {i+1} from {source} (score={score:.4f}, len={len(doc.page_content)}):")
    print(f"metadata: {doc.metadata}")
    print(doc.page_content[:200])
    print()

# --------------------------------------------- local model ----------------------------------------------
# Combine the query with the retrieved documents to form the context for the LLM.
# GPT-2/fian has a small context window (1024 tokens), so we cap the prompt size.
# MAX_CONTEXT_CHARS = 3000
# doc_lines = []
# for doc, _ in relevant_docs:
#     doc_lines.append(f"- {doc.page_content.strip()}")
# docs_block = "\n".join(doc_lines)

# combined_input = (
#     "Based on the following documents, answer the question with the start year only.\n"
#     f"{query}\n\n"
#     "Documents:\n"
#     f"{docs_block}\n\n"
#     "Provide a concise and accurate answer based on the documents. "
#     "If the information is not available, respond with "
#     "\"Information not found in the provided documents.\""
# )

# if len(combined_input) > MAX_CONTEXT_CHARS:
#     combined_input = combined_input[:MAX_CONTEXT_CHARS]

# using Hugging Face pipeline model for local LLM inference
# use flan-t5-small model for this example (instruction-tuned)
# max new tokens refer to the length of the output. The smaller it is the shorter the answer.
# llm = HuggingFacePipeline.from_model_id(
#     model_id="google/flan-t5-small",
#     task="text2text-generation",
#     pipeline_kwargs={"max_new_tokens": 128, "truncation": True},
# )

# ----------------------------------------------- OpenAI model ----------------------------------------------
 # Build a single text block from the retrieved documents.
 # Each doc is a LangChain Document; we take its text and format it as a bullet.
docs_block = "\n".join([f"- {doc.page_content.strip()}" for doc, _ in relevant_docs])
combined_input = (
    # Instruction to the LLM: answer the question using only the provided docs.
    "Based on the following documents, answer the question.\n"
    # The user query itself.
    f"{query}\n\n"
    # The retrieved context that the LLM should ground its answer on.
    "Documents:\n"
    f"{docs_block}\n\n"
    # Output constraints to keep the answer concise and honest.
    "Provide a concise and accurate answer based on the documents. "
    "If the information is not available, respond with "
    "\"Information not found in the provided documents.\""
)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
messages = [
    SystemMessage(content="You are a helpful assistant that answers using only the provided documents."),
    HumanMessage(content=combined_input),
]

result = llm.invoke(messages)
print("LLM Response:\n")
print("Content only:")
print(result.content)

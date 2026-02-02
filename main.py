import os
import shutil # use to clear database directory if needed


# these files will help to read text files, ppts, docs etc from a particular directory
from langchain_community.document_loaders import TextLoader, DirectoryLoader
# this is to chunk the text up
from langchain_text_splitters import CharacterTextSplitter
#These are the embedding models, Hugging face is local and free, open ai is paid
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
# this is the vector database ChromaDB -> can be hosted locally
from langchain_chroma import Chroma
# this is to load all environment variables
from dotenv import load_dotenv

load_dotenv()

def load_documents(directory_path="docs"):
    print(f"Loading documents from directory: {directory_path}")
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"The specified directory does not exist: {directory_path}")

    # load all text files from the specified directory
    # DirectoryLoader from langchain_community.document_loaders
    # glob="**/*.txt" will recursively load all .txt files in the directory and subdirectories
    # loader_cls=TextLoader specifies that we are loading text files
    loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader,loader_kwargs={"encoding": "utf-8"})

    # documents would have a list of 5 langchain Document objects
    documents = loader.load()

    # check if documents are loaded
    if len(documents) == 0:
        raise FileNotFoundError(f"No documents found in the directory: {directory_path}")
    
    for i, doc in enumerate(documents[:2]):  # print first 2 documents as a sample
        print(f"Document {i+1} - {doc.metadata['source']}: {len(doc.page_content)} characters")
        print(doc.page_content[:100])  # print first 500 characters
        print(f" metadata: {doc.metadata}")
    return documents

def split_documents(documents, chunk_size=800, chunk_overlap=0):
    print(f"Splitting documents into chunks of size {chunk_size} with overlap {chunk_overlap}")
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i, chunk in enumerate(chunks[:5]):  # print first 5 chunks as a sample
            print(f"Chunk {i+1}: {len(chunk.page_content)} characters")
            print(chunk.page_content[:100])  # print first 100 characters
            print(f" metadata: {chunk.metadata}")
            print("-"*20)

        if len(chunks) > 5:
            print(f"... and {len(chunks) - 5} more chunks.")

    return chunks

# create vector store using ChromaDB and store it locally
def create_vector_store(chunks,persist_directory="db/chroma_db",use_openai=False):
    print("Creating vector store using ChromaDB")

    if use_openai:
        print("Using OpenAI embeddings")
        # use OpenAI embeddings - you need to have OPENAI_API_KEY set in your environment variables
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY not found in environment variables!")
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        print("Using HuggingFace embeddings")
        # use HuggingFace embeddings for this example since its free
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Safety Check: If switching models, we MUST delete the old DB folder
    # This prevents the 'Dimension Mismatch' error
    if os.path.exists(persist_directory):
        print(f"Existing DB found at {persist_directory}. Replacing it to match the new model...")
        shutil.rmtree(persist_directory)
    
    print("Creating vectore store")
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_model, 
        persist_directory=persist_directory,
        # use consine similarity for text similarity
        # hnsw:space is a parameter for ChromaDB to set the distance metric
        # it stands for Heirarchical Navigable Small World
        # it is similar to KNN algorithm
        collection_metadata={"hnsw:space": "cosine"})
    
    print(f"Vector store created and persisted at: {persist_directory}")
    return vector_store

def main():
    print("Main Function")
    # this will load all documents from the docs/ directory
    documents = load_documents("docs")
    # next step would be to chunk these documents
    # for now we will use chunk size of 800 characters and no overlap and not tokens yet
    chunks = split_documents(documents, chunk_size=800, chunk_overlap=0)
    # we now need to store these chunks in a vector database
    vectorstore = create_vector_store(chunks,use_openai=False)

if __name__=="__main__":
    main()


# example of langchain document object
# documents = [
#     Document({
#     'page_content': 'Tesla, Inc. is an American electric vehicle and clean energy company based in Palo Alto, California. Tesla's current products include electric cars, battery energy storage from home to grid-scale, solar panels and solar roof tiles, as well as other related products and services.',
#     'metadata': {'source': 'docs/tesla.txt'}
#   }),
#     Document({
#     'page_content': 'SpaceX designs, manufactures and launches advanced rockets and spacecraft. The company was founded in 2002 to revolutionize space technology, with the ultimate goal of enabling people to live on other planets.',
#     'metadata': {'source': 'docs/spacex.txt'}
#   })
# ]
# # each document has two parts: page_content and metadata
import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="data/chroma")

def chunk_transcript(transcript, chunk_size=300, overlap=50):
    words = transcript.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def index_transcript(transcript, session_id="default"):
    collection = chroma_client.get_or_create_collection(name=f"transcript_{session_id}")
    
    existing = collection.count()
    if existing > 0:
        print(f"Transcript already indexed ({existing} chunks). Skipping.")
        return collection
    
    print("Chunking transcript...")
    chunks = chunk_transcript(transcript)
    print(f"Created {len(chunks)} chunks")
    
    print("Embedding and storing...")
    embeddings = embedder.encode(chunks).tolist()
    
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    print(f"Indexed {len(chunks)} chunks into ChromaDB\n")
    return collection

def retrieve(question, collection, top_k=4):
    question_embedding = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k
    )
    return results["documents"][0]

def answer_question(question, transcript, extraction, session_id="default"):
    collection = index_transcript(transcript, session_id)
    relevant_chunks = retrieve(question, collection)
    context = "\n---\n".join(relevant_chunks)
    
    prompt = f"""You are a helpful assistant answering questions about a transcript.
    
Use ONLY the context provided below to answer the question. 
If the answer is not clearly present in the context, say FLAG: followed by what's unclear.
Do not make up information.

EXTRACTED SUMMARY:
{extraction}

RELEVANT TRANSCRIPT SECTIONS:
{context}

QUESTION: {question}

ANSWER:"""

    response = client.chat.completions.create(
        model = "openrouter/free",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

def chat_loop(transcript_path="data/sample.txt", output_path="data/output.json"):
    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript = f.read()
    
    with open(output_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    
    extraction = saved["extraction"]
    content_type = saved["content_type"]
    
    print(f"\nTranscript loaded. Type your questions about this {content_type}.")
    print("Type 'quit' to exit.\n")
    
    while True:
        question = input("You: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            print("Exiting.")
            break
        if not question:
            continue
        
        answer = answer_question(question, transcript, extraction)
        print(f"\nAgent: {answer}\n")

if __name__ == "__main__":
    chat_loop()
from pypdf import PdfReader
import requests
import os
from dotenv import load_dotenv
import re
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Any

# STEP 1: Load environment variables
load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")

print(HF_API_KEY)
print(QDRANT_URL)

# STEP 2: load the embedding model & qdrant client
embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
client = QdrantClient(url="http://localhost:6333") # Qdrant Client initialization
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2" # LLM model

# STEP 3: Load and chunk the PDF
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def chunk_text(text, max_chars=900, overlap=150):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) <= max_chars:
            current += " " + sentence
        else:
            chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    return chunks # list of chunks/texts

text = "TABLE OF CONTENTS\n" + load_pdf("stephen_hawking_a_brief_history_of_time.pdf")
chunk_texts = chunk_text(text)
print(chunk_texts[0])
print(f"Total chunks created: {len(chunk_texts)}")

# STEP 4: Generate embeddings for all chunks
embeddings = embedding_model.encode(chunk_texts)
print(f"Generated {len(embeddings)} embeddings")

# STEP 5: Create Qdrant VectorDB collection
client.create_collection(
    collection_name="book_rag",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# STEP 6: Upload embeddings to Qdrant DB
points = []
for i, vector in enumerate(embeddings):
    points.append(
        PointStruct(
            id=i + 1,
            vector=vector.tolist(),   # important
            payload={"text": chunk_texts[i]}
        )
    )

operation_info = client.upsert(
    collection_name="book_rag",
    points=points,
    wait=True
)

# print(operation_info)

# STEP 7: Define the similar retieve function
def retrieve_similar_chunks(query, top_k=8):
    query_vector = embedding_model.encode(query).tolist()

    search_result = client.query_points(
        collection_name="book_rag",
        query=query_vector,
        limit=top_k
    )

    return [point.payload["text"] for point in search_result.points]

similar_chunks = retrieve_similar_chunks("What is black hole?")
for i, chunk in enumerate(similar_chunks):
    print(f"Similar Chunk {i+1}:\n{chunk}\n")

# STEP 8: Define LLM for response generation

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

def generate_answer(user_query: str, rag_context: List[Any], max_new_tokens=1000):
    """
    user_query   : question from user
    rag_context  : text retrieved from vector DB
    """
    rag_content = "\n".join(rag_context)
    
    prompt = f"""<s>[INST]
    You are a helpful assistant.
    Answer the user's question using ONLY the context provided in a single statement.
    If the answer is not in the context, say you don't know.

    Context:
    {rag_content}

    Question:
    {user_query}
    [/INST]
    """

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    print("Full Response:", response)

    # Remove prompt from response
    return response.split("[/INST]")[-1].strip()


response = generate_answer("What is a black hole?", similar_chunks)
print("Generated Response:", response)
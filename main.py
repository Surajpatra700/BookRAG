from fastapi import FastAPI, HTTPException
from pypdf import PdfReader
import re
import os
import torch
from dotenv import load_dotenv
from typing import List

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- INIT ----------------
load_dotenv()

app = FastAPI()

COLLECTION_NAME = "book_rag"
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
qdrant = QdrantClient(url="http://localhost:6333")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

# ---------------- HELPERS ----------------
def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text, max_chars=800):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""

    for s in sentences:
        if len(current) + len(s) <= max_chars:
            current += " " + s
        else:
            chunks.append(current.strip())
            current = s

    if current:
        chunks.append(current.strip())

    return chunks


def recreate_collection():
    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )


def generate_answer(question: str, context: List[str]) -> str:
    joined_context = "\n".join(context)

    prompt = f"""<s>[INST]
    You are an expert, precise, and trustworthy AI assistant.

    INSTRUCTIONS:
    - Answer the user's question using ONLY the information present in the given context.
    - Do NOT use any outside knowledge.
    - Do NOT make assumptions or guesses.
    - If the answer is not explicitly found in the context, respond exactly with:
    "I don't know based on the provided context."

    ANSWERING RULES:
    - Be clear, concise, and accurate.
    - If the answer requires explanation, explain step-by-step.
    - If the answer is a definition, start with a clear one-sentence definition.
    - If the answer contains multiple points, format them as bullet points.
    - Do NOT repeat the question.
    - Do NOT mention the word "context" in the final answer.

    CONTEXT:
    {joined_context}

    QUESTION:
    {question}

    FINAL ANSWER:
    [/INST]
    """

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(output[0], skip_special_tokens=True).split("[/INST]")[-1].strip()


# ---------------- ENDPOINTS ----------------
@app.post("/uploadbook")
def upload_book(pdf_path: str):
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=400, detail="PDF file not found")

    recreate_collection()
    text = load_pdf(pdf_path)
    chunks = chunk_text(text)

    embeddings = embedding_model.encode(chunks)

    points = [
        PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={"text": chunks[i]}
        )
        for i in range(len(chunks))
    ]

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

    return {"status": "success", "chunks_uploaded": len(chunks)}


@app.post("/result")
def ask_question(question: str):
    query_vector = embedding_model.encode(question).tolist()

    search = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=3
    )

    retrieved_chunks = [p.payload["text"] for p in search.points]
    answer = generate_answer(question, retrieved_chunks)

    return {
        "question": question,
        "answer": answer
    }

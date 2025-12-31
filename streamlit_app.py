import streamlit as st
import requests

API_URL = "http://localhost:7676"

st.set_page_config(
    page_title="📘 Book RAG Assistant",
    layout="wide"
)

st.title("📘 Book RAG Question Answering System")
st.caption("Upload a book once. Ask unlimited questions.")

# ---------------- UPLOAD ----------------
st.subheader("📂 Upload Book")

pdf_path = st.text_input(
    "Enter local PDF path",
    placeholder="C:/Users/HP/Desktop/Suraj(2)/book-rag/stephen_hawking_a_brief_history_of_time.pdf"
)

if st.button("Upload & Index Book"):
    with st.spinner("Processing book..."):
        res = requests.post(
            f"{API_URL}/uploadbook",
            params={"pdf_path": pdf_path}
        )

        if res.status_code == 200:
            st.success(f"Book indexed successfully ✅\nChunks: {res.json()['chunks_uploaded']}")
        else:
            st.error("Failed to upload book")

st.divider()

# ---------------- QA ----------------
st.subheader("❓ Ask a Question")

question = st.text_area("Your Question", height=100)

if st.button("Get Answer"):
    with st.spinner("Thinking..."):
        res = requests.post(
            f"{API_URL}/result",
            params={"question": question}
        )

        print(f"Response:: {res.json()}")

        if res.status_code == 200:
            st.markdown("### 🧠 Answer")
            st.write(res.json()["answer"])
        else:
            st.error("Error generating answer")

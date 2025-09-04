import streamlit as st
from dotenv import load_dotenv
import os
import requests
import json
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.llms import HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
import numpy as np
from duckduckgo_search import DDGS

# --- Load environment variables ---
load_dotenv()

# --- Load embedding model ---
if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embedding_model = st.session_state.embedding_model
embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- Load FLAN-T5 base model locally ---
if "llm_pipeline" not in st.session_state:
    with st.spinner("Loading FLAN-T5 base model locally..."):
        st.session_state.llm_pipeline = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            tokenizer="google/flan-t5-base",
            max_length=300,
            temperature=0.1
        )
llm = HuggingFacePipeline(pipeline=st.session_state.llm_pipeline)

# --- DuckDuckGo Web Search Function ---
def search_web_duckduckgo(query):
    """Search the web using DuckDuckGo"""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
            if results:
                # Combine the top results into context
                context = "\n".join([f"{i+1}. {result['title']}: {result['body']}" for i, result in enumerate(results[:3])])
                return context
            else:
                return f"No web results found for: {query}"
    except Exception as e:
        return f"Web search error: {str(e)}"

def perform_web_search(query):
    """Perform web search and display results"""
    st.warning("No relevant info found in PDF. Searching the web...")
    web_context = search_web_duckduckgo(query)
    
    if web_context and not web_context.startswith("Web search error") and not web_context.startswith("No web results"):
        # Create a document from web content
        web_doc = Document(page_content=web_context)
        
        # Process with LLM
        chain = load_qa_chain(llm, chain_type="stuff")
        web_answer = chain.run(input_documents=[web_doc], question=query)
        
        if web_answer.strip() and web_answer.lower() != query.lower():
            st.success("🌐 Answer from Web:")
            st.write(web_answer)
        else:
            st.error("❌ Could not generate a proper answer from web search results.")
            st.info("Try rephrasing your question or upload a more relevant document.")
    else:
        st.error("❌ Web search failed or returned no results.")
        st.info("Try rephrasing your question.")

# --- Streamlit UI ---
st.header("📝 DocuBot")

with st.sidebar:
    st.title("📚 My Notes")
    file = st.file_uploader("Upload notes (PDF)", type="pdf")

# Initialize session state for document processing
if "processed" not in st.session_state:
    st.session_state.processed = False
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if file and not st.session_state.processed:
    with st.spinner("📄 Extracting text..."):
        pdf = PdfReader(file)
        text = "".join(page.extract_text() or "" for page in pdf.pages)
        if not text.strip():
            st.error("No text could be extracted from this PDF.")
            st.stop()

    with st.spinner("🔪 Splitting text..."):
        splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)
        chunks = splitter.split_text(text)
        if len(chunks) > 30:
            chunks = chunks[:30]
            st.warning("Limiting to first 30 chunks.")

    with st.spinner("📦 Indexing..."):
        # Create documents from chunks
        documents = [Document(page_content=chunk) for chunk in chunks]
        # Create FAISS vector store
        st.session_state.vector_store = FAISS.from_documents(documents, embedding_function)
        st.session_state.processed = True

    st.success("✅ Document processed successfully!")

user_query = st.text_input("🔍 Type your query here:")
    
if user_query:
    if st.session_state.vector_store:
        with st.spinner("🔍 Searching for answers..."):
            # Search for similar documents
            matching_docs = st.session_state.vector_store.similarity_search(user_query, k=3)
            
            # Check if we found relevant content in PDF
            relevant_content_found = False
            pdf_answer = ""
            
            if matching_docs:
                # Calculate similarity scores to determine relevance
                query_embedding = embedding_model.encode([user_query])[0]
                doc_embeddings = embedding_model.encode([doc.page_content for doc in matching_docs])
                
                # Calculate cosine similarities
                similarities = []
                for doc_embedding in doc_embeddings:
                    similarity = np.dot(query_embedding, doc_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                    )
                    similarities.append(similarity)  # Fixed: changed 'sim' to 'similarity'
                
                # Consider content relevant if any similarity is above threshold
                relevant_content_found = any(sim > 0.3 for sim in similarities)
                
                if relevant_content_found:
                    # Use PDF content
                    chain = load_qa_chain(llm, chain_type="stuff")
                    pdf_answer = chain.run(input_documents=matching_docs, question=user_query)
            
            if relevant_content_found and pdf_answer.strip() and pdf_answer.lower() != user_query.lower():
                st.success("✅ Answer from PDF:")
                st.write(pdf_answer)
            else:
                # Fall back to web search
                perform_web_search(user_query)
    else:
        # No PDF uploaded, directly search the web
        perform_web_search(user_query)
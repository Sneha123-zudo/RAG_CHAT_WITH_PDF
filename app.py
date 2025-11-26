import streamlit as st
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

load_dotenv()

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200
    )
    return text_splitter.split_text(text)


def get_vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")


def get_conversational_chain():
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    prompt = """
    Answer the question as detailed as possible from the provided context.
    If the answer is not in the provided context, say:
    "answer is not available in the context".

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return tokenizer, model, prompt


def user_input(user_question):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    docs = db.similarity_search(user_question)

    context = "\n\n".join([d.page_content for d in docs])

    tokenizer, model, prompt = get_conversational_chain()

    prompt_text = prompt.format(
        context=context,
        question=user_question
    )

    inputs = tokenizer(
      prompt_text,
      return_tensors="pt",
      truncation=True,
      max_length=1024
    )

    outputs = model.generate(
    **inputs,
    max_new_tokens=600,        
    min_new_tokens=150,        
    do_sample=True,           
    temperature=0.9,           
    top_p=0.92,                
    top_k=50,                 
    length_penalty=1.5,        
    repetition_penalty=1.2     
)

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)


    st.write("Reply:", answer)


def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF 💁")

    question = st.text_input("Ask a Question from the PDF Files:")

    if question:
        user_input(question)

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader(
            "Upload PDF Files", accept_multiple_files=True
        )

        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                text = get_pdf_text(pdf_docs)
                chunks = get_text_chunks(text)
                get_vector_store(chunks)
                st.success("Done!")


if __name__ == "__main__":
    main()

import streamlit as st
import os
from utils.rag_pipeline import create_vectorstore, create_qa_chain

st.set_page_config(page_title="PDF Ask Me Anything (RAG)", layout="wide")

st.title("📄 PDF Ask Me Anything (RAG System)")
st.write("Upload a PDF and ask any question about it.")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file is not None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF Uploaded Successfully!")

    with st.spinner("Processing PDF and creating embeddings..."):
        vectorstore = create_vectorstore("temp.pdf")
        st.success("Vectorstore Created!")

    qa_chain = create_qa_chain(vectorstore)

    question = st.text_input("Ask a question about the PDF:")

    if question:
        with st.spinner("Generating answer..."):
            response = qa_chain.invoke({"input": question})

        st.subheader(" Answer:")
        st.write(response["answer"])

        with st.expander(" Source Chunks"):
            for doc in response["context"]:
                st.write(doc.page_content)
import streamlit as st
from backend import load_documents, build_vectorstore, build_qa_chain

st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("📚 AI Research Assistant")

# -------------------------------
# Build or load QA chain in session
# -------------------------------
if "qa_chain" not in st.session_state:
    try:
        with st.spinner("Building/loading knowledge base..."):
            # Load documents
            docs = load_documents("docs/")
            
            # Build/load vectorstore (cached as vectorstore.pkl)
            vectorstore = build_vectorstore(docs)
            
            # Build QA chain
            st.session_state.qa_chain = build_qa_chain(vectorstore)
        st.success("Knowledge base is ready!")
    except Exception as e:
        st.error(f"Error building knowledge base: {e}")

# -------------------------------
# Ask questions
# -------------------------------
question = st.text_input("Ask a question about your documents:")

if question:
    if "qa_chain" in st.session_state:
        try:
            with st.spinner("Thinking..."):
                result = st.session_state.qa_chain(question)
                st.write("### Answer")
                st.write(result["result"])

                st.write("### Sources")
                for src in result["source_documents"]:
                    st.write(f"- {src.metadata['source']}")
        except Exception as e:
            st.error(f"Error during QA: {e}")
    else:
        st.error("QA chain is not initialized yet. Please wait for the knowledge base to load.")

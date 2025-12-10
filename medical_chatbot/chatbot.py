import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import streamlit as st
from dotenv import load_dotenv, find_dotenv
import traceback

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA


def load_llm(repo_id, hf_token):
    """Load LLM with reliable alternatives that avoid inference API issues"""
    
   
    
    try:
        from langchain_community.llms import Ollama
        # Test if Ollama is running
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            return Ollama(
                model="llama2", 
                temperature=0.5
            )
    except (ImportError, requests.exceptions.RequestException):
        pass
    
   
    try:
        from langchain_community.llms import HuggingFacePipeline
        from transformers import pipeline
        
       
        pipe = pipeline(
            "text-generation",
            model="microsoft/DialoGPT-small",
            tokenizer="microsoft/DialoGPT-small",
            max_new_tokens=200,
            temperature=0.5,
            do_sample=True,
            device=-1 
        )
        
        return HuggingFacePipeline(pipeline=pipe)
    except ImportError:
        pass

@st.cache_resource
def get_vectorstore():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        return FAISS.load_local(
            "vectorstore/db_faiss", 
            embedding_model, 
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        st.error(f"❌ Error loading vectorstore: {e}")
        return None

def set_custom_prompt(template):
    return PromptTemplate(template=template, input_variables=["context", "question"])

def main():
    st.title("🏥 Medical Chatbot Assistant")
    st.markdown("Ask me anything about medical topics!")

    load_dotenv(find_dotenv())
    HF_TOKEN = os.getenv("HF_TOKEN")

    if not HF_TOKEN:
        st.error("❌ Hugging Face token not found. Make sure .env file is configured.")
        st.info("Create a .env file with: HF_TOKEN=your_hugging_face_token_here")
        return

    MODEL_OPTIONS = [
        "google/flan-t5-small",
        "google/flan-t5-base", 
        "microsoft/DialoGPT-small",
        "bigscience/bloom-560m"
    ]
    
    selected_model = st.selectbox("Choose Model:", MODEL_OPTIONS, index=0)
    
   

    if 'messages' not in st.session_state:
        st.session_state.messages = []

  
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).markdown(msg["content"])

    prompt = st.chat_input("Ask about medical topics...")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("🔍 Searching knowledge base..."):
            try:
                vectorstore = get_vectorstore()
                
                if vectorstore is None:
                    st.error("❌ Could not load knowledge base.")
                    return

                
                llm = load_llm(selected_model, HF_TOKEN)
                
                if llm is None :
                    
                    st.info("🔄 Using simple document retrieval (LLM unavailable)")
                    
                    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                    docs = retriever.get_relevant_documents(prompt)
                    
                    if docs:
                        response_text = "Based on the knowledge base, here's relevant information:\n\n"
                        for i, doc in enumerate(docs, 1):
                            response_text += f"**Source {i}:**\n{doc.page_content[:300]}...\n\n"
                        response_text += "\n⚠️ **Important:** Please consult healthcare professionals for medical advice."
                    else:
                        response_text = "Sorry, I couldn't find relevant information in the knowledge base for your question."
                    
                    st.chat_message("assistant").markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                    return

            
                CUSTOM_PROMPT = """You are a helpful medical assistant. Use the provided context to answer the question accurately.

Context: {context}

Question: {question}

Instructions:
- Answer based on the provided context
- If the context doesn't contain enough information, say so
- Provide clear, helpful responses
- Always recommend consulting healthcare professionals for serious concerns

Answer:"""

                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT)}
                )

                response = qa_chain.invoke({"query": prompt})
                result = response["result"]
                sources = response["source_documents"]

                st.chat_message("assistant").markdown(result)
                st.session_state.messages.append({"role": "assistant", "content": result})

            
                if sources:
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(sources, 1):
                            st.write(f"**Source {i}:**")
                            st.write(source.page_content[:200] + "...")
                            st.write("---")

            except Exception as e:
                error_msg = str(e)
                st.error(f"❌ Error: {error_msg}")
                
                # Specific error handling
                if "StopIteration" in error_msg:
                    st.error("🔧 **Model Access Issue**: The selected model may not be available or supported.")
                    st.info("💡 **Try this**: Check the 'Use Simple Q&A' option above, or try a different model.")
                elif "'InferenceClient' object has no attribute 'post'" in error_msg:
                    st.error("🔧 **Fix Required**: Version compatibility issue!")
                    st.code("pip install huggingface_hub==0.16.4")
                
               
                with st.expander("🐛 Full Error Details"):
                    st.text(traceback.format_exc())

 

if __name__ == "__main__":
    main()

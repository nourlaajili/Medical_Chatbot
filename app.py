import streamlit as st
from chatbot import MedicalRAGChatbot
from agentic_rag_xai import AgenticRAG, format_explanation_text

st.title("Chatbot Médical avec XAI 🔍")

base = MedicalRAGChatbot()
agent = AgenticRAG(base)

query = st.text_input("Pose une question médicale :")

if st.button("Envoyer") and query:
    answer, explain = agent.ask_with_explain(query)
    st.write(answer)

    with st.expander("🧠 Explication XAI (Agentic RAG)"):
        st.text(format_explanation_text(explain))

        if explain.get("records_sample"):
            st.dataframe(explain["records_sample"])

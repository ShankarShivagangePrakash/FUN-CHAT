import streamlit as st
from llm import get_llm
from prompt import build_prompt
import os

st.set_page_config(page_title="Fun Chat", page_icon="💬")

st.title("Fun Chat — GPT Powered")
st.write("Type a question and get a response from GPT-4.")

# instantiate LLM via factory — keeps replacement simple
llm = get_llm()

# Chat input
question = st.text_area("Your question", height=120)
if st.button("Ask") and question.strip():
    with st.spinner("Thinking..."):
        prompt = build_prompt(question)
        try:
            answer = llm.generate(prompt)
        except Exception as e:
            st.error(f"LLM error: {e}")
        else:
            st.subheader("Answer")
            st.write(answer)

# Simple instructions
st.markdown("---")
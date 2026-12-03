import streamlit as st
import os
from openai import RateLimitError
from dotenv import load_dotenv

from config.header import setup_chat_page_header
from config.rag_config import app_config
from typing import cast

from openai import Stream
from openai.types.responses import ResponseStreamEvent

load_dotenv()

api_key = os.getenv("API_KEY")
ai_model = os.getenv("AI_MODEL")
    

client, embedder, collection = app_config(api_key=api_key)

setup_chat_page_header()

MAX_HISTORY = 6
 
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    if message["role"] == "token":
        st.caption(f"*Total tokens: {message["content"]}*")
    else:
        st.chat_message(message["role"]).write(message["content"])
    

if question := st.chat_input("Ask about company policy: "):
    st.chat_message("user").write(question)
    
    history = st.session_state.messages[-MAX_HISTORY:]
    
    question_embedding = embedder.encode([question])
    
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=4
    )
    retrieved_chunks = results["documents"][0]
    
    context = "\n\n---\n\n".join(retrieved_chunks)
        
    system_prompt = """
        Answer the question using only the context provided.
        Use the context for company policy. For Philippine labor law (DOLE), use web search. Only say you don't know if neither has the answer.
    """
    response_guideline = """
        Make your response look a natural human response.
        Avoid these or any robot or chatbot like response:
        - Based on the context...
        - Based on the PDF document...
    """
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
    
    placeholder = st.chat_message("assistant").empty()
    
    try:
        stream = cast(
            Stream[ResponseStreamEvent],
            client.responses.create(
                model=ai_model,
                input=[
                    {"role": "system", "content": system_prompt + response_guideline},
                    *history,
                    {"role": "user", "content": user_prompt},
                ],
                tools=[{"type": "web_search"}],
                max_output_tokens=800,
                stream=True
            ),
        )

        def text_chunks():
            for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
                elif event.type == "response.reasoning_summary_text.delta":
                    placeholder.markdown("Thinking...")
                elif event.type == "response.completed":
                    st.caption(f"*Total tokens: {event.response.usage.total_tokens}*")
                elif event.type == "response.failed":
                    st.error(event.response.error.message)
                    st.stop()

        answer = placeholder.write_stream(text_chunks())

    except RateLimitError:
        st.error("We are experiencing an issue. Please try again later.")
        st.stop()        
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer})
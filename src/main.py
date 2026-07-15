import streamlit as st
from langchain_helper import get_qa_chain, create_vector_db

st.set_page_config(layout="wide")
st.title("📊 AI Customer Operations Hub & Sentiment Tracker")

# 1. Initialize session metrics cleanly if they don't exist yet
if "positive" not in st.session_state: st.session_state.positive = 0
if "negative" not in st.session_state: st.session_state.negative = 0
if "neutral" not in st.session_state: st.session_state.neutral = 0
if "last_query" not in st.session_state: st.session_state.last_query = ""
if "last_response" not in st.session_state: st.session_state.last_response = ""

# 2. Render Metric Rows at the top
col1, col2, col3 = st.columns(3)
col1.metric("🟢 Positive Interactions", st.session_state.positive)
col2.metric("🔴 Escalated Negative Cases", st.session_state.negative)
col3.metric("🟣 Neutral Inquiries", st.session_state.neutral)

# 3. Sidebar Controls
with st.sidebar:
    st.header("📁 Database Controls")
    if st.button("Create Knowledgebase"):
        with st.spinner("Compiling Knowledge Base..."):
            create_vector_db()
            st.success("faiss_index compiled successfully!")

# 4. Input Text Box
user_query = st.text_input("💬 Enter Customer Inquiry:")

if user_query:
    cleaned_query = user_query.strip()
    
    # SHIELD: Only run if this is a brand-new message submission
    if st.session_state.last_query != cleaned_query:
        with st.spinner("Processing customer interaction metrics..."):
            chain = get_qa_chain()
            response = chain({"query": user_query})
            result_text = response["result"]
            
            # Update metrics exactly ONCE per true action
            if "[SENTIMENT DETECTED]: Negative" in result_text or "Negative" in result_text[:50]:
                st.session_state.negative += 1
            elif "[SENTIMENT DETECTED]: Positive" in result_text or "Positive" in result_text[:50]:
                st.session_state.positive += 1
            else:
                st.session_state.neutral += 1
            
            # Save state data to prevent repeating loops
            st.session_state.last_query = cleaned_query
            st.session_state.last_response = result_text
            st.rerun()

# 5. Render the actual bot response underneath cleanly
if st.session_state.last_response and user_query:
    st.markdown("---")
    st.markdown("### 🤖 Agent Sentiment Analysis & Response")
    st.info(st.session_state.last_response)
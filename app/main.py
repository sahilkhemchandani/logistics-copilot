import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.rag_pipeline import LogisticsCopilot

# Page config
st.set_page_config(
    page_title="LogiBot — Logistics Copilot",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
 .main-header { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
 .sub-header { color: #666; font-size: 0.9rem; margin-bottom: 1.5rem; }
 .metric-card { background: #f8f9fa; padding: 1rem; border-radius: 8px; border-left: 4px solid #0066cc; }
 .source-chip { background: #e8f0fe; color: #1967d2; padding: 2px 10px;
 border-radius: 12px; font-size: 0.8rem; margin: 2px; display: inline-block; }
 .stChatMessage { border-radius: 12px; }
</style>
""",
    unsafe_allow_html=True,
)

# Load copilot (cached)
@st.cache_resource
def load_copilot():
    return LogisticsCopilot()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/delivery.png", width=60)
    st.title("LogiBot Settings")
    top_k = st.slider(
        "Documents to retrieve",
        3,
        10,
        5,
        help="More docs = richer context but slower response",
    )
    show_sources = st.toggle("Show source documents", value=True)
    show_chunks = st.toggle("Show retrieved chunks", value=False)

    st.divider()
    st.markdown("**Sample Queries**")
    sample_queries = [
        "Which customers have the highest SLA breach rate?",
        "What are the top 3 routes with most delays?",
        "Show billing errors found this year",
        "Average delay days for Mumbai to Chennai route",
        "Which carrier has the best on-time performance?",
        "Customers with ground rent above INR 50,000",
        "Most common reasons for shipment delays",
        "Compare SLA performance across all carriers",
    ]
    for q in sample_queries:
        if st.button(q, key=q, use_container_width=True):
            st.session_state.pending_query = q

# Main area
st.markdown(
    '<div class="main-header"> Logistics Copilot</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Ask questions about your freight operations in plain English</div>',
    unsafe_allow_html=True,
)

# Metrics row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Shipments", "10,000")
col2.metric("Customers", "200")
col3.metric("Routes", "35")
col4.metric("Data Period", "2024–2025")
st.divider()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources") and show_sources:
            st.markdown(
                "**Sources:** " +
                " ".join([
                    f'<span class="source-chip">{s}</span>'
                    for s in msg["sources"][:5]
                ]),
                unsafe_allow_html=True,
            )

# Handle pending query from sidebar buttons
query = st.session_state.pop("pending_query", None)

# Chat input
if prompt := (st.chat_input("Ask about shipments, SLA, billing, routes...") or query):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        copilot = load_copilot()

        with st.spinner("Searching logistics data..."):
            try:
                stream, sources, chunks = copilot.stream_query(prompt, top_k=top_k)

                # Stream response
                response_text = st.write_stream(stream)

                # Show sources
                if show_sources and sources:
                    st.markdown(
                        "**Sources:** " +
                        " ".join([
                            f'<span class="source-chip">{s}</span>'
                            for s in sources[:5]
                        ]),
                        unsafe_allow_html=True,
                    )

                # Show raw chunks (debug mode)
                if show_chunks:
                    with st.expander("Retrieved document chunks"):
                        for i, chunk in enumerate(chunks, 1):
                            st.markdown(
                                f"**Chunk {i}** (relevance: {chunk['relevance_score']})"
                            )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_text,
                    "sources": sources,
                })
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Footer
st.divider()
st.caption(
    "LogiBot v1.0 | Powered by Gemini + ChromaDB + LangChain | Built by Sahil Khemchandani"
)

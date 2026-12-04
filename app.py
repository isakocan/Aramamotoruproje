"""BLM3120 – Çok ajanlı yıldız tahmini uygulaması.   Çalıştırma:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Yorum Yıldızı · Multi-Agent", page_icon="⭐", layout="wide")

pages = [
    st.Page("gui/page_dataset.py", title="Dataset Manager", icon="📊", default=True),
    st.Page("gui/page_workflow.py", title="Workflow Runner & Agent Monitor", icon="🤖"),
    st.Page("gui/page_results.py", title="Results & Analysis", icon="📈"),
]
st.navigation(pages).run()

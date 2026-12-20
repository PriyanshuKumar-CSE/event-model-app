"""Entry point: two pages. Run with `streamlit run app.py`."""
import streamlit as st

st.set_page_config(page_title="Event model", page_icon="🛣️", layout="wide")
st.navigation([
    st.Page("model_page.py", title="Try the model", icon="🛣️", default=True),
    st.Page("explain_page.py", title="How it works", icon="📖"),
]).run()

"""Point d'entrée du dashboard : `streamlit run app.py`."""
import streamlit as st

st.set_page_config(page_title="Prudential — Risque assurance-vie", page_icon="🛡️", layout="wide")

pages = [
    st.Page("vues/accueil.py", title="Accueil", icon=":material/home:", default=True),
    st.Page("vues/exploration.py", title="Exploration des données", icon=":material/query_stats:"),
]
st.navigation(pages).run()

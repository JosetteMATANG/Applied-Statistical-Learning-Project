import streamlit as st

from commun import AUTEURS, COURS, URL_DEPOT, URL_KAGGLE, style_page

style_page()

st.title("Évaluer le risque d'un dossier d'assurance-vie")
st.markdown(
    "<p class='note'>Projet " + COURS + " · " + " · ".join(AUTEURS) + "</p>",
    unsafe_allow_html=True)

st.markdown("""
Pour accorder une assurance-vie, un assureur doit d'abord évaluer le **niveau de risque** de chaque demandeur.
Ce processus de souscription est long : examens médicaux, questionnaires, vérifications. Ce dashboard présente
un modèle qui prédit ce niveau de risque directement à partir des informations du dossier, à partir des données
publiques de la compétition Kaggle **Prudential Life Insurance Assessment**.
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dossiers", "59 381")
c2.metric("Variables explicatives", "126")
c3.metric("Niveaux de risque", "8")
c4.metric("Meilleur modèle (QWK test)", "0,656")

st.subheader("La cible : un niveau de risque de 1 à 8")
st.markdown("""
La variable `Response` est **ordinale** : 1 correspond au risque le plus élevé et 8 au risque le plus faible.
Se tromper d'un niveau est moins grave que de se tromper de six. C'est pourquoi les modèles sont évalués avec le
**Quadratic Weighted Kappa (QWK)**, qui pénalise une erreur selon le carré de son écart : 1 = accord parfait,
0 = pas mieux que le hasard.

Les 126 variables sont **anonymisées et normalisées** (l'âge, la taille ou l'IMC sont ramenés entre 0 et 1) :
on peut étudier leur lien avec le risque, mais pas leur donner une signification métier précise.
""")

st.subheader("Comment utiliser ce dashboard")
a, b, c = st.columns(3)
with a.container(border=True):
    st.markdown("#### :material/home: Accueil")
    st.markdown("Vous y êtes : le contexte, les données et le mode d'emploi.")
with b.container(border=True):
    st.markdown("#### :material/query_stats: Exploration")
    st.markdown("""
- **Vue d'ensemble** : la base et la distribution du risque
- **Valeurs manquantes** : où elles sont et ce qu'elles révèlent
- **Family_Hist** : une découverte qui change le prétraitement
- **Liens avec le risque** : les variables les plus associées à la cible
- **Explorateur** : n'importe laquelle des 126 variables, en détail

Les filtres de la barre latérale (âge, type de produit) s'appliquent à tous les onglets.
""")
    st.page_link("vues/exploration.py", label="Ouvrir l'exploration", icon=":material/arrow_forward:")
with c.container(border=True):
    st.markdown("#### :material/model_training: Prédiction")
    st.markdown("""
Choisissez un dossier réel du jeu de test, modifiez ses principales caractéristiques et observez
le niveau de risque prédit par le meilleur modèle, ainsi que les variables qui expliquent cette prédiction.

*Page en cours de construction.*
""")

st.subheader("Ce qu'il faut retenir de l'étude")
st.markdown("""
- **Des variables « éclatées »** : `Family_Hist_2` et `Family_Hist_3` ne sont jamais renseignées en même temps
  (idem pour 4 et 5). Il s'agit d'une même information répartie sur deux colonnes ; on les fusionne au lieu de les imputer.
- **Le manque est une information** : qu'une variable soit absente du dossier est lié au niveau de risque
  (jusqu'à plus d'un niveau d'écart). Les modèles conservent cette information.
- **La règle de décision compte autant que le modèle** : un LightGBM entraîné en régression, dont les prédictions
  sont converties en classes par des seuils optimisés pour le QWK, atteint **0,656** sur le jeu de test,
  contre environ 0,57 pour les meilleurs classifieurs.
""")

st.divider()
st.markdown(
    f"<p class='note'>Données : <a href='{URL_KAGGLE}'>Kaggle — Prudential Life Insurance Assessment</a> · "
    f"Code : <a href='{URL_DEPOT}'>dépôt GitHub</a> · Les données sont anonymisées ; ce dashboard est un "
    f"projet académique et non un outil de souscription.</p>", unsafe_allow_html=True)

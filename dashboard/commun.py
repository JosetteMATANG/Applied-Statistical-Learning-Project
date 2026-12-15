"""Éléments partagés par toutes les pages : données, typage des variables, statistiques, style des graphiques."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy.stats import kruskal

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
URL_DONNEES = ("https://raw.githubusercontent.com/JosetteMATANG/"
               "Applied-Statistical-Learning-Project/refs/heads/main/train.csv")
URL_DEPOT = "https://github.com/JosetteMATANG/Applied-Statistical-Learning-Project"
URL_KAGGLE = "https://www.kaggle.com/competitions/prudential-life-insurance-assessment"
AUTEURS = ["Josette MATANG", "Dunand KOULEME", "Paul KENGNE"]         
COURS = "Applied Statistical Learning — ENSAE Paris"

# Palette : ordre fixe des couleurs (lisible par les daltoniens) et rampe séquentielle pour la cible ordinale
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLEUS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
GRIS_TEXTE = "#4a4a4a"

pio.templates["dashboard"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=GRIS_TEXTE),
    colorway=PALETTE,
    plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(gridcolor="#ececec", zerolinecolor="#cfcfcf", linecolor="#cfcfcf"),
    yaxis=dict(gridcolor="#ececec", zerolinecolor="#cfcfcf", linecolor="#cfcfcf"),
    margin=dict(l=10, r=10, t=50, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
))
pio.templates.default = "dashboard"

# --------------------------------------------------------------------------------------
# Typage des variables (description Kaggle)
# --------------------------------------------------------------------------------------
CONTINUES = ["Product_Info_4", "Ins_Age", "Ht", "Wt", "BMI", "Employment_Info_1", "Employment_Info_4",
             "Employment_Info_6", "Insurance_History_5", "Family_Hist_2", "Family_Hist_3",
             "Family_Hist_4", "Family_Hist_5"]
DISCRETES = ["Medical_History_1", "Medical_History_10", "Medical_History_15", "Medical_History_24",
             "Medical_History_32"]
MOTS_CLES = [f"Medical_Keyword_{i}" for i in range(1, 49)]

GROUPES = {
    "Produit": ("Product_Info_", "Caractéristiques du produit d'assurance demandé"),
    "Âge et mensurations": (None, "Âge, taille, poids et IMC de l'assuré (normalisés)"),
    "Emploi": ("Employment_Info_", "Situation professionnelle de l'assuré"),
    "Informations assuré": ("InsuredInfo_", "Informations administratives sur l'assuré"),
    "Historique d'assurance": ("Insurance_History_", "Contrats et antécédents d'assurance"),
    "Antécédents familiaux": ("Family_Hist_", "Antécédents médicaux de la famille"),
    "Antécédents médicaux": ("Medical_History_", "Antécédents médicaux de l'assuré"),
    "Mots-clés médicaux": ("Medical_Keyword_", "Présence (1) ou absence (0) de mots-clés dans le dossier médical"),
}
MENSURATIONS = ["Ins_Age", "Ht", "Wt", "BMI"]


def groupe_de(variable):
    if variable in MENSURATIONS:
        return "Âge et mensurations"
    for nom, (prefixe, _) in GROUPES.items():
        if prefixe and variable.startswith(prefixe):
            return nom
    return "Autre"


def type_de(variable):
    if variable in CONTINUES:
        return "continue"
    if variable in DISCRETES:
        return "discrète"
    if variable in MOTS_CLES:
        return "binaire (mot-clé)"
    return "catégorielle"


# --------------------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------------------
# train.csv à la racine du dépôt (le dossier dashboard/ est dans le dépôt) ; à défaut, téléchargement GitHub
CHEMIN_LOCAL = Path(__file__).resolve().parent.parent / "train.csv"


@st.cache_data(show_spinner="Chargement des données…")
def charger_donnees():
    source = CHEMIN_LOCAL if CHEMIN_LOCAL.exists() else URL_DONNEES
    df = pd.read_csv(source, sep=";")
    if df.shape[1] == 1:                       # fichier séparé par des virgules
        df = pd.read_csv(source, sep=",")
    # famille de produit = lettre de Product_Info_2 (concat évite un DataFrame fragmenté)
    return pd.concat([df, df["Product_Info_2"].str[0].rename("PI2_lettre")], axis=1)


def variables_explicatives(df):
    return [c for c in df.columns if c not in ("Id", "Response", "PI2_lettre")]


@st.cache_data(show_spinner=False)
def filtrer(age_min, age_max, lettres):
    df = charger_donnees()
    masque = df["Ins_Age"].between(age_min, age_max) & df["PI2_lettre"].isin(lettres)
    return df.loc[masque]


# --------------------------------------------------------------------------------------
# Statistiques
# --------------------------------------------------------------------------------------
def epsilon_carre(y, groupes):
    """Taille d'effet de Kruskal-Wallis : (H - k + 1) / (n - k), entre 0 et 1."""
    s = pd.DataFrame({"y": y, "g": groupes}).dropna()
    paquets = [g["y"].values for _, g in s.groupby("g")]
    if len(paquets) <= 1:
        return np.nan
    h, _ = kruskal(*paquets)
    n, k = len(s), len(paquets)
    return max(0.0, (h - k + 1) / (n - k))


@st.cache_data(show_spinner="Calcul des associations avec la cible…")
def associations(age_min, age_max, lettres):
    df = filtrer(age_min, age_max, lettres)
    lignes = []
    for c in variables_explicatives(df):
        t = type_de(c)
        if t in ("continue", "discrète"):
            mesure, valeur = "Spearman ρ", df[c].corr(df["Response"], method="spearman")
        elif t == "catégorielle":
            mesure, valeur = "ε² Kruskal-Wallis", epsilon_carre(df["Response"], df[c])
        else:
            avec = df.loc[df[c] == 1, "Response"].mean()
            mesure, valeur = "Écart de Response moyenne", avec - df["Response"].mean()
        lignes.append({"Variable": c, "Groupe": groupe_de(c), "Type": t, "Mesure": mesure,
                       "Valeur": valeur, "% manquants": df[c].isna().mean() * 100})
    return pd.DataFrame(lignes)


def ecart_manquants(df, variables):
    """Response moyenne des dossiers où la variable manque, moins celle des dossiers où elle est observée."""
    lignes = []
    for c in variables:
        manq = df[c].isna()
        if manq.sum() == 0 or (~manq).sum() == 0:
            continue
        lignes.append({"Variable": c, "n manquants": int(manq.sum()),
                       "Response moyenne (manquante)": df.loc[manq, "Response"].mean(),
                       "Response moyenne (observée)": df.loc[~manq, "Response"].mean()})
    out = pd.DataFrame(lignes)
    if not out.empty:
        out["Écart"] = out["Response moyenne (manquante)"] - out["Response moyenne (observée)"]
    return out


# --------------------------------------------------------------------------------------
# Mise en forme
# --------------------------------------------------------------------------------------
def style_page():
    st.markdown("""
        <style>
        .block-container {padding-top: 2.2rem; max-width: 1300px;}
        div[data-testid="stMetric"] {background: #f6f9fe; border: 1px solid #e3ecf8;
             border-radius: 10px; padding: 12px 16px;}
        div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #4a4a4a;}
        .note {color: #5f6b7a; font-size: 0.9rem;}
        </style>""", unsafe_allow_html=True)


def figure(fig, hauteur=380, titre=None):
    fig.update_layout(height=hauteur, title=dict(text=titre, x=0, font=dict(size=15)) if titre else None)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
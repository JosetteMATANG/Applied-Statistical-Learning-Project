import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from commun import (BLEUS, GROUPES, PALETTE, associations, charger_donnees, ecart_manquants, figure,
                    filtrer, groupe_de, style_page, type_de, variables_explicatives)

style_page()
st.title("Exploration des données")

complet = charger_donnees()
VARIABLES = variables_explicatives(complet)
CLASSES = list(range(1, 9))

# --------------------------------------------------------------------------------------
# Filtres (barre latérale)
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Filtres")
    age = st.slider("Âge de l'assuré (normalisé)", 0.0, 1.0, (0.0, 1.0), step=0.05,
                    help="Ins_Age est ramené entre 0 (plus jeune) et 1 (plus âgé).")
    lettres_dispo = sorted(complet["PI2_lettre"].unique())
    lettres = st.multiselect("Famille de produit (lettre de Product_Info_2)", lettres_dispo, default=lettres_dispo)
    if not lettres:
        st.warning("Sélectionnez au moins une famille de produit.")
        st.stop()

df = filtrer(age[0], age[1], tuple(lettres))
assoc = associations(age[0], age[1], tuple(lettres))
st.sidebar.markdown(f"**{len(df):,}** dossiers sélectionnés sur {len(complet):,}".replace(",", " "))
if len(df) < 200:
    st.warning("Moins de 200 dossiers sélectionnés : les statistiques ci-dessous sont peu fiables.")


def distribution_response(sous_df, groupes, ordre=None, nom_groupe=""):
    """Barres empilées à 100 % : répartition de Response (rampe séquentielle, la cible est ordinale)."""
    tab = pd.crosstab(groupes, sous_df["Response"], normalize="index").reindex(columns=CLASSES, fill_value=0) * 100
    if ordre is not None:
        tab = tab.loc[[o for o in ordre if o in tab.index]]
    fig = go.Figure()
    for k in CLASSES:
        fig.add_bar(y=[str(i) for i in tab.index], x=tab[k], name=str(k), orientation="h",
                    marker=dict(color=BLEUS[k - 1], line=dict(color="white", width=1)),
                    hovertemplate=f"{nom_groupe} %{{y}}<br>Response {k} : %{{x:.1f}} %<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.35, xaxis=dict(title=None, range=[0, 100], ticksuffix=" %"),
                      yaxis=dict(title=nom_groupe, type="category"),
                      legend=dict(title=dict(text="Response :", side="left"), orientation="h", y=-0.2, x=0.5, xanchor="center",
                                  yanchor="top", traceorder="normal"),
                      margin=dict(b=70))
    return fig


onglets = st.tabs(["Vue d'ensemble", "Valeurs manquantes", "Family_Hist", "Liens avec le risque", "Explorateur"])

# ======================================================================================
# 1. Vue d'ensemble
# ======================================================================================
with onglets[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dossiers", f"{len(df):,}".replace(",", " "))
    c2.metric("Variables explicatives", len(VARIABLES))
    c3.metric("Cellules manquantes", f"{df[VARIABLES].isna().mean().mean() * 100:.1f} %")
    filtre_actif = len(df) < len(complet)
    c4.metric("Response moyenne", f"{df['Response'].mean():.2f}",
              delta=(f"{df['Response'].mean() - complet['Response'].mean():+.2f} vs base complète"
                     if filtre_actif else None),
              help="Plus la valeur est élevée, plus le risque est faible.")

    freq = df["Response"].value_counts(normalize=True).reindex(CLASSES, fill_value=0) * 100
    fig = go.Figure(go.Bar(x=CLASSES, y=freq.values, marker=dict(color=BLEUS, cornerradius=4),
                           text=[f"{v:.1f} %" for v in freq.values], textposition="outside",
                           hovertemplate="Response %{x} : %{y:.1f} %<extra></extra>"))
    fig.update_layout(xaxis=dict(title="Response (1 = risque le plus élevé, 8 = le plus faible)", dtick=1),
                      yaxis=dict(title="% des dossiers", range=[0, freq.max() * 1.18]))
    figure(fig, 360, "Distribution du niveau de risque")
    st.markdown("<p class='note'>La cible est déséquilibrée : la classe 8 regroupe un tiers des dossiers, "
                "les classes 3 et 4 moins de 3 % chacune.</p>", unsafe_allow_html=True)

    st.markdown("<p style='font-weight:700;font-size:15px;margin:18px 0 6px 0'>Les 8 groupes de variables</p>",
                unsafe_allow_html=True)
    resume = pd.DataFrame({"Variable": VARIABLES})
    resume["Groupe"] = resume["Variable"].map(groupe_de)
    resume["Type"] = resume["Variable"].map(type_de)
    tableau = (resume.groupby("Groupe")
               .agg(Variables=("Variable", "size"),
                    Types=("Type", lambda t: ", ".join(f"{v} {k}" for k, v in t.value_counts().items())))
               .reindex(GROUPES.keys()))
    tableau.insert(0, "Contenu", [GROUPES[g][1] for g in tableau.index])
    st.dataframe(tableau, width="stretch",
                 column_config={"Contenu": st.column_config.TextColumn(width="large"),
                                "Variables": st.column_config.NumberColumn(width="small")})

# ======================================================================================
# 2. Valeurs manquantes
# ======================================================================================
with onglets[1]:
    taux = df[VARIABLES].isna().mean().mul(100)
    taux = taux[taux > 0].sort_values()
    st.markdown(f"**{len(taux)} variables** sur {len(VARIABLES)} ont des valeurs manquantes. "
                "Toutes les autres sont complètes.")
    gauche, droite = st.columns(2)
    with gauche:
        fig = go.Figure(go.Bar(x=taux.values, y=taux.index, orientation="h",
                               marker=dict(color=PALETTE[0], cornerradius=4),
                               text=[f"{v:.1f} %" for v in taux.values], textposition="outside",
                               hovertemplate="%{y} : %{x:.1f} % manquants<extra></extra>"))
        fig.add_vline(x=80, line=dict(color="#9a9a9a", dash="dash", width=1),
                      annotation_text="80 %", annotation_position="top")
        fig.update_layout(xaxis=dict(title="% de valeurs manquantes", range=[0, 112]))
        figure(fig, 430, "Taux de valeurs manquantes")
    with droite:
        ecart = ecart_manquants(df, taux.index)
        ecart = ecart[ecart["n manquants"] >= 0.01 * len(df)].sort_values("Écart")
        fig = go.Figure(go.Bar(
            x=ecart["Écart"], y=ecart["Variable"], orientation="h",
            marker=dict(color=[PALETTE[1] if v < 0 else PALETTE[0] for v in ecart["Écart"]], cornerradius=4),
            customdata=ecart[["Response moyenne (manquante)", "Response moyenne (observée)", "n manquants"]],
            hovertemplate=("%{y}<br>Manquante : %{customdata[0]:.2f} (n = %{customdata[2]})"
                           "<br>Observée : %{customdata[1]:.2f}<extra></extra>")))
        fig.add_vline(x=0, line=dict(color="#7a7a7a", width=1))
        fig.update_layout(xaxis=dict(title="Response moyenne (manquante) − (observée)"))
        figure(fig, 430, "Le manque est-il lié au risque ?")
    st.info("**Lecture.** Quand `Medical_History_15` manque, la Response moyenne est plus d'un niveau au-dessus "
            "(risque plus faible) : les valeurs ne manquent pas au hasard. Les modèles conservent donc un "
            "indicateur de valeur manquante pour chaque variable imputée. Seules les variables avec au moins 1 % "
            "de valeurs manquantes sont représentées à droite.", icon=":material/lightbulb:")

# ======================================================================================
# 3. Family_Hist
# ======================================================================================
with onglets[2]:
    st.markdown("""
Les quatre variables `Family_Hist_2` à `Family_Hist_5` ont entre 30 % et 70 % de valeurs manquantes.
En croisant leurs motifs de présence, on observe qu'**elles ne sont jamais renseignées simultanément par paire**.
""")
    paires = [("Family_Hist_2", "Family_Hist_3"), ("Family_Hist_4", "Family_Hist_5")]
    cols = st.columns(2)
    for col, (a, b) in zip(cols, paires):
        with col:
            etat = lambda s: np.where(s.notna(), "observée", "manquante")
            tab = pd.crosstab(etat(df[a]), etat(df[b])).reindex(index=["observée", "manquante"],
                                                                   columns=["observée", "manquante"], fill_value=0)
            fig = px.imshow(tab.values, x=[f"{b} {c}" for c in tab.columns], y=[f"{a} {i}" for i in tab.index],
                            color_continuous_scale=["#f4f8fd"] + BLEUS[1:], aspect="auto")
            fig.update_traces(texttemplate="%{z:,d}", hovertemplate="%{y}<br>%{x}<br>%{z:,d} dossiers<extra></extra>",
                              textfont_size=15)
            fig.update_layout(separators=", ")
            fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
            figure(fig, 260, f"Co-présence {a[-1]} / {b[-1]}")
            ensemble = int((df[a].notna() & df[b].notna()).sum())
            union = (df[a].notna() | df[b].notna()).mean() * 100
            st.metric(f"Dossiers où {a[-1]} et {b[-1]} sont observées ensemble", ensemble,
                      help=f"Au moins l'une des deux est observée dans {union:.1f} % des dossiers.")

    gauche, droite = st.columns([1.3, 1])
    with gauche:
        fig = make_subplots(rows=1, cols=2, subplot_titles=["2 vs 3", "4 vs 5"], shared_yaxes=True)
        for j, (a, b) in enumerate(paires, start=1):
            for i, v in enumerate((a, b)):
                fig.add_histogram(x=df[v].dropna(), histnorm="probability density", nbinsx=40, opacity=0.6,
                                  name=v, marker_color=PALETTE[i + 2 * (j - 1)], row=1, col=j)
        fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=-0.2),
                          yaxis_title="densité")
        fig.update_xaxes(title_text="valeur normalisée")
        figure(fig, 360, "Distributions comparées")
    with droite:
        source = np.where(df["Family_Hist_2"].notna(), "FH_2 observée",
                          np.where(df["Family_Hist_3"].notna(), "FH_3 observée", "aucune"))
        fig = go.Figure()
        for i, s in enumerate(["FH_2 observée", "FH_3 observée", "aucune"]):
            fig.add_box(y=df.loc[source == s, "Ins_Age"], name=s, marker_color=PALETTE[i], boxpoints=False)
        fig.update_layout(showlegend=False, yaxis_title="Ins_Age (normalisé)")
        figure(fig, 360, "Âge de l'assuré selon la colonne renseignée")
    st.info("**Conséquence.** Ces deux colonnes mesurent vraisemblablement la même grandeur, ventilée selon une "
            "modalité cachée (les deux sous-populations n'ont pas le même âge). Imputer `Family_Hist_3` quand "
            "`Family_Hist_2` est renseignée reviendrait à inventer une valeur qui n'existe pas. On fusionne donc "
            "chaque paire en une variable, avec un indicateur de la colonne d'origine : le taux de valeurs "
            "manquantes tombe à environ 6 % (paire 2/3) et 3 % (paire 4/5).", icon=":material/lightbulb:")

# ======================================================================================
# 4. Liens avec le risque
# ======================================================================================
with onglets[3]:
    st.markdown("""
Chaque type de variable a sa mesure d'association avec `Response` :
- **continues et discrètes** : corrélation de Spearman ρ (entre −1 et 1, signe = sens du lien) ;
- **catégorielles** : ε² de Kruskal-Wallis (entre 0 et 1, part de la variabilité de Response expliquée par les modalités) ;
- **mots-clés médicaux** : écart entre la Response moyenne des dossiers qui ont le mot-clé et la moyenne générale.

Ces mesures sont bivariées : elles ne tiennent pas compte des autres variables et ne disent rien de la causalité.
""")
    n_top = st.slider("Nombre de variables affichées", 5, 30, 12, key="ntop")

    def barres(sous, titre, signe=True):
        sous = sous.reindex(sous["Valeur"].abs().sort_values(ascending=False).index).head(n_top).iloc[::-1]
        couleurs = [PALETTE[1] if (signe and v < 0) else PALETTE[0] for v in sous["Valeur"]]
        fig = go.Figure(go.Bar(x=sous["Valeur"], y=sous["Variable"], orientation="h",
                               marker=dict(color=couleurs, cornerradius=4),
                               customdata=sous[["% manquants"]],
                               hovertemplate="%{y} : %{x:.3f}<br>%{customdata[0]:.1f} % manquants<extra></extra>"))
        fig.add_vline(x=0, line=dict(color="#7a7a7a", width=1))
        fig.update_layout(xaxis_title=sous["Mesure"].iloc[0])
        figure(fig, 120 + 24 * len(sous), titre)

    g1, g2 = st.columns(2)
    with g1:
        barres(assoc[assoc["Type"].isin(["continue", "discrète"])], "Continues et discrètes (Spearman)")
    with g2:
        barres(assoc[assoc["Type"] == "catégorielle"], "Catégorielles (ε² de Kruskal-Wallis)", signe=False)
    barres(assoc[assoc["Type"] == "binaire (mot-clé)"], "Mots-clés médicaux (écart de Response moyenne)")
    st.info("**Lecture.** Un ρ négatif (orange) signifie que la Response baisse, donc que le risque augmente, "
            "quand la variable augmente : c'est le cas de l'IMC et de l'âge. Quelques mots-clés médicaux "
            "(3, 38…) font baisser la Response moyenne de près de 3 niveaux alors que la plupart ont un effet "
            "faible : c'est pourquoi les 48 indicatrices sont gardées telles quelles plutôt que seulement additionnées.",
            icon=":material/lightbulb:")
    with st.expander("Table complète des associations"):
        st.dataframe(assoc.sort_values("Valeur", key=abs, ascending=False)
                     .style.format({"Valeur": "{:.3f}", "% manquants": "{:.1f}"}),
                     width="stretch", hide_index=True)

# ======================================================================================
# 5. Explorateur
# ======================================================================================
with onglets[4]:
    s1, s2 = st.columns(2)
    groupe = s1.selectbox("Groupe de variables", list(GROUPES.keys()))
    candidates = [v for v in VARIABLES if groupe_de(v) == groupe]
    var = s2.selectbox("Variable", candidates)
    t = type_de(var)
    ligne = assoc.set_index("Variable").loc[var]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Type", t.replace(" (mot-clé)", ""))
    m2.metric("Valeurs manquantes", f"{df[var].isna().mean() * 100:.1f} %")
    m3.metric("Valeurs distinctes", df[var].nunique())
    m4.metric(ligne["Mesure"], f"{ligne['Valeur']:.3f}" if pd.notna(ligne["Valeur"]) else "—")

    if t in ("continue", "discrète"):
        gauche, droite = st.columns(2)
        with gauche:
            fig = go.Figure(go.Histogram(x=df[var].dropna(), nbinsx=50, marker_color=PALETTE[0],
                                         hovertemplate="%{x} : %{y} dossiers<extra></extra>"))
            fig.update_traces(marker_line=dict(color="white", width=1))
            fig.update_layout(xaxis_title=var, yaxis_title="nombre de dossiers", bargap=0.02)
            figure(fig, 360, f"Distribution de {var}")
        with droite:
            fig = go.Figure()
            for k in CLASSES:
                fig.add_box(y=df.loc[df["Response"] == k, var], name=str(k), marker_color=BLEUS[k - 1],
                            boxpoints=False, showlegend=False)
            fig.update_layout(xaxis=dict(title="Response", type="category"), yaxis_title=var)
            figure(fig, 360, f"{var} selon le niveau de risque")
        if df[var].isna().any():
            e = ecart_manquants(df, [var]).iloc[0]
            st.markdown(f"Response moyenne quand `{var}` **manque** : **{e['Response moyenne (manquante)']:.2f}** "
                        f"(n = {e['n manquants']}) · quand elle est **observée** : "
                        f"**{e['Response moyenne (observée)']:.2f}**.")

    elif t == "catégorielle":
        effectifs = df[var].value_counts()
        if len(effectifs) > 15:
            st.caption(f"{len(effectifs)} modalités : seules les 15 plus fréquentes sont détaillées, "
                       "les autres sont regroupées dans « Autres ».")
            garder = effectifs.index[:15]
            modalites = df[var].where(df[var].isin(garder), "Autres").astype(str)
        else:
            modalites = df[var].astype(str)
        moy = df.groupby(modalites)["Response"].mean().sort_values()
        gauche, droite = st.columns([1, 1.4])
        with gauche:
            eff = modalites.value_counts().reindex(moy.index)
            fig = go.Figure(go.Bar(x=eff.values, y=eff.index, orientation="h",
                                   marker=dict(color=PALETTE[0], cornerradius=4),
                                   hovertemplate="modalité %{y} : %{x} dossiers<extra></extra>"))
            fig.update_layout(xaxis_title="nombre de dossiers", yaxis=dict(type="category", title=var), bargap=0.35)
            figure(fig, max(300, 170 + 26 * len(eff)), "Effectif par modalité")
        with droite:
            figure(distribution_response(df, modalites, ordre=list(moy.index), nom_groupe=var),
                   max(300, 170 + 26 * len(moy)), "Niveau de risque par modalité (trié par Response moyenne)")

    else:  # mot-clé médical
        presence = df[var].map({0: "absent", 1: "présent"})
        gauche, droite = st.columns([1, 1.4])
        with gauche:
            st.metric("Dossiers avec ce mot-clé", f"{df[var].mean() * 100:.2f} %")
            moy = df.groupby(presence)["Response"].mean()
            st.metric("Response moyenne si présent", f"{moy.get('présent', np.nan):.2f}",
                      delta=f"{moy.get('présent', np.nan) - moy.get('absent', np.nan):+.2f} vs absent")
        with droite:
            fig = go.Figure()
            for i, etat in enumerate(["absent", "présent"]):
                f = df.loc[presence == etat, "Response"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
                fig.add_bar(x=CLASSES, y=f.values * 100, name=f"mot-clé {etat}", marker_color=PALETTE[i],
                            marker_cornerradius=4,
                            hovertemplate=f"{etat} · Response %{{x}} : %{{y:.1f}} %<extra></extra>")
            fig.update_layout(barmode="group", xaxis=dict(title="Response", dtick=1),
                              yaxis_title="% des dossiers", legend=dict(orientation="h", y=1.12))
            figure(fig, 360, "Distribution du risque selon la présence du mot-clé")

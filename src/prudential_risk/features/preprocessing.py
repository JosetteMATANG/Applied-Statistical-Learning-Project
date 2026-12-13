"""Prétraitement des données Prudential Life Insurance Assessment.

Code mis au point et validé dans ``01_preprocessing.ipynb`` (même dossier).

La pipeline enchaîne quatre transformateurs scikit-learn, appris sur l'apprentissage
puis appliqués tels quels à la validation, au test et aux nouvelles demandes :

1. ``ColumnSelector``    : garde les colonnes retenues (supprime Id, Response,
                           les variables à plus de 80 % de NaN et les variables écartées par l'EDA).
2. ``ClusterImputer``    : impute les NaN à partir des clusters d'un K-means.
3. ``KeywordCounter``    : ajoute le nombre de mots-clés médicaux par demande.
4. ``OneHotCategoricals``: regroupe les modalités rares puis encode les variables
                           catégorielles en one-hot.

Exemple ::

    pipeline = build_preprocessing_pipeline()
    X_train_prepared = pipeline.fit_transform(df_train)
    X_new_prepared = pipeline.transform(df_new)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

# =============================================================================
# CONSTANTES : IDENTIFIANT, CIBLE ET TYPES DE VARIABLES (description officielle Kaggle)
# =============================================================================
ID_COL = "Id"
TARGET = "Response"

CONT_VARS = ["Product_Info_4", "Ins_Age", "Ht", "Wt", "BMI",
             "Employment_Info_1", "Employment_Info_4", "Employment_Info_6",
             "Insurance_History_5",
             "Family_Hist_2", "Family_Hist_3", "Family_Hist_4", "Family_Hist_5"]
DISC_VARS = ["Medical_History_1", "Medical_History_10", "Medical_History_15",
             "Medical_History_24", "Medical_History_32"]
KEYWORD_PREFIX = "Medical_Keyword_"

# Variables écartées d'après l'EDA (02_eda.ipynb) :
# - redondantes : fortement corrélées à une autre variable et avec plus de NaN ;
# - Medical_History_2 : 579 modalités et un lien très faible avec la cible.
EDA_VARS_TO_DROP = ("Family_Hist_2", "Family_Hist_4", "Medical_History_10", "Wt", "Medical_History_2")

# Nom de la variable créée : nombre de mots-clés médicaux présents dans la demande
N_KEYWORDS_COL = "nb_mots_cles_medicaux"

# Modalités rares : moins de 0,5 % des demandes de l'apprentissage, regroupées sous ce nom
MIN_FREQUENCY = 0.005
RARE_LABEL = "autre"


def variable_type(col: str) -> str:
    """Type d'une colonne : continue, discrète, binaire, comptage ou catégorielle."""
    if col in CONT_VARS:
        return "continue"
    if col in DISC_VARS:
        return "discrète"
    if col.startswith(KEYWORD_PREFIX):
        return "binaire"
    if col == N_KEYWORDS_COL:
        return "comptage"
    return "catégorielle"


# =============================================================================
# 1. SÉLECTION DES COLONNES
# =============================================================================
class ColumnSelector(BaseEstimator, TransformerMixin):
    """Garde uniquement les colonnes retenues à l'apprentissage, dans le même ordre.

    Sont écartées : l'identifiant, la cible, les variables ayant plus de ``nan_threshold``
    de valeurs manquantes à l'apprentissage, et les variables de ``vars_to_drop``.
    À la transformation, les colonnes en trop sont ignorées et une colonne attendue
    mais absente provoque une erreur explicite (plutôt qu'une imputation silencieuse).
    """

    def __init__(self, nan_threshold: float = 0.80, vars_to_drop: tuple = EDA_VARS_TO_DROP):
        self.nan_threshold = nan_threshold
        self.vars_to_drop = vars_to_drop

    def fit(self, X: pd.DataFrame, y=None):
        features = [c for c in X.columns if c not in (ID_COL, TARGET)]
        nan_rate = X[features].isna().mean()
        self.high_nan_vars_ = sorted(nan_rate[nan_rate > self.nan_threshold].index)

        dropped = set(self.high_nan_vars_) | set(self.vars_to_drop)
        self.kept_columns_ = [c for c in features if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "kept_columns_")
        missing = [c for c in self.kept_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Colonnes attendues absentes des données : {missing}")
        return X[self.kept_columns_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.array(self.kept_columns_, dtype=object)


# =============================================================================
# 2. IMPUTATION PAR CLUSTERS (K-MEANS)
# =============================================================================
class ClusterImputer(BaseEstimator, TransformerMixin):
    """Impute les valeurs manquantes à partir du cluster K-means de chaque demande.

    - Clustering : variables numériques sans aucun NaN à l'apprentissage ; continues et
      discrètes standardisées, binaires laissées en 0/1 (sinon les mots-clés rares créent
      de minuscules clusters).
    - Imputation, par cluster : moyenne (continues), moyenne arrondie (discrètes),
      mode (catégorielles et binaires). Toutes les colonnes reçoivent une règle, pour
      qu'une nouvelle demande puisse avoir un NaN n'importe où.
    - Une nouvelle demande avec un NaN dans une variable de clustering est d'abord
      complétée par la statistique globale de l'apprentissage, le temps d'être affectée.
    """

    def __init__(self, n_clusters: int = 10, n_init: int = 10, random_state: int = 42):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state

    # -------------------------------------------------------------------------
    # Statistique d'imputation d'une colonne, selon son type
    # -------------------------------------------------------------------------
    @staticmethod
    def _statistic(s: pd.Series, col: str):
        kind = variable_type(col)
        if kind == "discrète":
            return np.round(s.mean())             # np.round accepte un NaN sans erreur
        if kind in ("catégorielle", "binaire"):
            return s.mode().iloc[0] if s.notna().any() else np.nan
        return s.mean()

    def fit(self, X: pd.DataFrame, y=None):
        # Variables de clustering : numériques et complètes à l'apprentissage
        numeric = [c for c in X.columns if variable_type(c) != "catégorielle"]
        self.clustering_vars_ = [c for c in numeric if X[c].notna().all()]
        scaled = [c for c in self.clustering_vars_ if variable_type(c) != "binaire"]
        binary = [c for c in self.clustering_vars_ if variable_type(c) == "binaire"]

        # Mise à l'échelle puis K-means
        self.scaler_ = ColumnTransformer([
            ("standardisation", StandardScaler(), scaled),
            ("binaires", "passthrough", binary),
        ]).fit(X[self.clustering_vars_])
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=self.n_init,
                              random_state=self.random_state)
        self.kmeans_.fit(self.scaler_.transform(X[self.clustering_vars_]))

        # Valeurs de secours pour affecter une demande qui aurait un NaN de clustering
        self.clustering_fill_values_ = pd.Series(
            {c: self._statistic(X[c], c) for c in self.clustering_vars_})

        # Statistiques d'imputation : une ligne par cluster, une colonne par variable.
        # "col=col" fige le nom de la colonne dans la fonction anonyme.
        groups = X.groupby(self.assign_clusters(X))
        stats = pd.DataFrame({col: groups[col].agg(lambda s, col=col: self._statistic(s, col))
                              for col in X.columns})
        # Repli sur la statistique globale si une colonne est vide dans un cluster
        self.global_stats_ = pd.Series({col: self._statistic(X[col], col) for col in X.columns})
        self.imputation_stats_ = stats.fillna(self.global_stats_)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        return self

    def assign_clusters(self, X: pd.DataFrame) -> pd.Series:
        """Cluster le plus proche de chaque demande (projection, sans réentraîner le K-means)."""
        check_is_fitted(self, "kmeans_")
        Z = self.scaler_.transform(X[self.clustering_vars_].fillna(self.clustering_fill_values_))
        return pd.Series(self.kmeans_.predict(Z), index=X.index, name="cluster")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "imputation_stats_")
        # Pour chaque demande, la ligne de statistiques de son cluster, alignée sur l'index de X
        fill_values = self.imputation_stats_.loc[self.assign_clusters(X).values].set_index(X.index)
        return X.fillna(fill_values)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


# =============================================================================
# 3. NOMBRE DE MOTS-CLÉS MÉDICAUX
# =============================================================================
class KeywordCounter(BaseEstimator, TransformerMixin):
    """Ajoute la colonne ``nb_mots_cles_medicaux`` : nombre de Medical_Keyword_* égaux à 1."""

    def fit(self, X: pd.DataFrame, y=None):
        self.keyword_vars_ = [c for c in X.columns if c.startswith(KEYWORD_PREFIX)]
        self.feature_names_out_ = np.array([*X.columns, N_KEYWORDS_COL], dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "keyword_vars_")
        return X.assign(**{N_KEYWORDS_COL: X[self.keyword_vars_].sum(axis=1)})

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


# =============================================================================
# 4. ENCODAGE ONE-HOT DES VARIABLES CATÉGORIELLES
# =============================================================================
class OneHotCategoricals(BaseEstimator, TransformerMixin):
    """Regroupe les modalités rares puis encode les variables catégorielles en one-hot.

    - Les modalités vues dans moins de ``min_frequency`` des demandes de l'apprentissage sont
      regroupées dans la modalité ``"autre"`` ; si ce groupe est lui-même rare, elles rejoignent
      la modalité la plus fréquente. Une modalité inconnue (nouvelle demande) suit la même règle.
    - Une variable à deux modalités (après regroupement) ne garde qu'une indicatrice
      (``drop="if_binary"``) : la seconde serait exactement redondante.
    - Les colonnes non catégorielles restent inchangées et sont placées en premier
      (ordre d'origine), puis les indicatrices one-hot.
    """

    def __init__(self, min_frequency: float = MIN_FREQUENCY):
        self.min_frequency = min_frequency

    # -------------------------------------------------------------------------
    # Modalités sous forme de texte : un code numérique 2 ou 2.0 donne toujours "2"
    # -------------------------------------------------------------------------
    @staticmethod
    def _as_labels(s: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(s):
            return s.round().astype("Int64").astype(str)
        return s.astype(str)

    def _group_rare(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {v: self._as_labels(X[v]).map(self.groupings_[v][0]).fillna(self.groupings_[v][1])
             for v in self.categorical_vars_},
            index=X.index,
        )

    def fit(self, X: pd.DataFrame, y=None):
        self.categorical_vars_ = [c for c in X.columns if variable_type(c) == "catégorielle"]
        self.other_vars_ = [c for c in X.columns if c not in self.categorical_vars_]

        # Correspondance modalité -> groupe, et groupe attribué aux modalités inconnues
        self.groupings_ = {}
        for v in self.categorical_vars_:
            freq = self._as_labels(X[v]).value_counts(normalize=True)
            rare = freq[freq < self.min_frequency]
            target = RARE_LABEL if rare.sum() >= self.min_frequency else freq.index[0]
            self.groupings_[v] = ({m: (target if m in rare.index else m) for m in freq.index}, target)

        # Après le regroupement, aucune modalité ne peut être inconnue de l'encodeur
        self.encoder_ = OneHotEncoder(drop="if_binary", sparse_output=False)
        self.encoder_.fit(self._group_rare(X))
        self.feature_names_out_ = np.array(
            [*self.other_vars_, *self.encoder_.get_feature_names_out(self.categorical_vars_)], dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "encoder_")
        encoded = pd.DataFrame(self.encoder_.transform(self._group_rare(X)),
                               columns=self.encoder_.get_feature_names_out(self.categorical_vars_),
                               index=X.index)
        return pd.concat([X[self.other_vars_], encoded], axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


# =============================================================================
# PIPELINE COMPLÈTE
# =============================================================================
def build_preprocessing_pipeline(n_clusters: int = 10, random_state: int = 42,
                                 nan_threshold: float = 0.80,
                                 vars_to_drop: tuple = EDA_VARS_TO_DROP,
                                 min_frequency: float = MIN_FREQUENCY) -> Pipeline:
    """Construit la pipeline de prétraitement (non entraînée)."""
    return Pipeline([
        ("selection", ColumnSelector(nan_threshold=nan_threshold, vars_to_drop=vars_to_drop)),
        ("imputation", ClusterImputer(n_clusters=n_clusters, random_state=random_state)),
        ("mots_cles", KeywordCounter()),
        ("encodage", OneHotCategoricals(min_frequency=min_frequency)),
    ])

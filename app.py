# Tableau de bord · Les annulations de deux hôtels (Lisbonne et Algarve)
# Master 1 CGAO · IA et Machine Learning · étape 4 du projet
# Reprend exactement les choix du notebook : nettoyage (étape 1),
# indicateurs (étape 2), modèle et seuil (étape 3).
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve

st.set_page_config(page_title="Annulations hôtelières", layout="wide")


# Mise en forme des nombres à la française (comme dans le notebook)
def fr(nombre, decimales=0):
    return f"{nombre:,.{decimales}f}".replace(",", " ").replace(".", ",")


def pc(proportion):
    return f"{100 * proportion:.1f}".replace(".", ",") + " %"


def euros(montant):
    # Les gros montants en millions, pour qu'ils ne soient pas coupés à l'écran
    if montant >= 1_000_000:
        return fr(montant / 1_000_000, 2) + " M€"
    return fr(montant) + " €"


# 1. Les données : chargement et nettoyage (étape 1 du notebook)
@st.cache_data  # le fichier n'est lu et nettoyé qu'une fois, puis gardé en mémoire
def charger_donnees():
    # On cherche le fichier à côté de app.py, puis dans le dossier parent
    dossier = Path(__file__).parent
    for chemin in [dossier / "reservations_hotels.csv", dossier.parent / "reservations_hotels.csv"]:
        if chemin.exists():
            return preparer(pd.read_csv(chemin))
    st.error("Fichier reservations_hotels.csv introuvable : il doit être dans le même dossier que app.py.")
    st.stop()


def preparer(donnees):
    # Les anomalies retirées en 1.6
    prix_negatif = donnees["prix_nuit"] < 0
    prix_demesure = donnees["prix_nuit"] > 1000
    sans_adulte = donnees["adultes"] == 0   # un enfant ne peut pas réserver seul
    propres = donnees[~(prix_negatif | prix_demesure | sans_adulte)].copy()
    propres["enfants"] = propres["enfants"].fillna(0)        # correction de 1.6
    propres["ca"] = propres["prix_nuit"] * propres["nuits"]   # CA estimé (1.7)
    propres["annee_mois"] = propres["date_arrivee"].str[:7]   # mois d'arrivée (2.3)
    return propres


propres = charger_donnees()

# 2. Le modèle (étape 3 du notebook)
COLONNES = ["hotel", "mois", "delai_reservation", "nuits", "adultes", "enfants",
            "segment", "type_client", "client_habitue", "annulations_precedentes",
            "depot", "prix_nuit", "demandes_speciales"]
QUALITATIVES = ["hotel", "mois", "segment", "type_client", "depot"]
SEUIL_SURRESERVATION = 0.7   # seuil recommandé en 3.7 (précision)
SEUIL_RELANCE = 0.4          # seuil pour une relance du client (rappel)


@st.cache_resource  # le modèle n'est entraîné qu'une fois, au démarrage
def entrainer_modele(propres):
    X = pd.get_dummies(propres[COLONNES], columns=QUALITATIVES, dtype=int)
    y = propres["annulee"]
    entrainement = propres["date_arrivee"] < "2017-01-01"   # découpage chronologique
    modele = LogisticRegression(max_iter=3000)
    modele.fit(X[entrainement], y[entrainement])
    proba_test = modele.predict_proba(X[~entrainement])[:, 1]
    return modele, list(X.columns), y[~entrainement], proba_test


modele, colonnes_X, y_test, proba_test = entrainer_modele(propres)

# 3. Les filtres, dans la barre latérale
st.sidebar.header("Filtres")
hotels = st.sidebar.multiselect("Hôtel", ["Lisbonne", "Algarve"], default=["Lisbonne", "Algarve"])
mois_disponibles = sorted(propres["annee_mois"].unique())
debut, fin = st.sidebar.select_slider("Période d'arrivée", options=mois_disponibles,
                                      value=(mois_disponibles[0], mois_disponibles[-1]))
st.sidebar.caption("Les filtres s'appliquent aux indicateurs, pas au modèle.")

selection = propres[propres["hotel"].isin(hotels)
                    & (propres["annee_mois"] >= debut) & (propres["annee_mois"] <= fin)]

# 4. Les indicateurs (définitions de la question 2.1)
st.title("Les annulations de deux hôtels portugais")
st.caption(f"Arrivées de {debut} à {fin} · {', '.join(hotels) if hotels else 'aucun hôtel'}")

if selection.empty:
    st.warning("Aucune réservation pour ces filtres.")
    st.stop()

venues = selection[selection["annulee"] == 0]
annulees = selection[selection["annulee"] == 1]
ca_realise = venues["ca"].sum()
nuits_vendues = venues["nuits"].sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Taux d'annulation", pc(selection["annulee"].mean()))
c2.metric("CA réalisé (estimé)", euros(ca_realise), help=f"Montant exact : {fr(ca_realise)} €")
c3.metric("Nuits vendues", fr(nuits_vendues))
c4.metric("Prix moyen par nuit", fr(ca_realise / nuits_vendues, 2) + " €" if nuits_vendues else "–")
c5.metric("CA des réservations annulées", euros(annulees["ca"].sum()),
          help=f"Montant exact : {fr(annulees['ca'].sum())} €")
st.caption("CA réalisé : prix × nuits des réservations non annulées, estimé (pas un montant encaissé). "
           "CA annulé : montant potentiel ; une partie a pu être compensée (dépôts, chambres revendues).")

# 5. Les graphiques
g1, g2 = st.columns(2)
with g1:
    st.subheader("CA réalisé par mois (€)")
    ca_mois = venues.groupby(["annee_mois", "hotel"])["ca"].sum().unstack()
    # Mêmes couleurs que dans le notebook : Lisbonne en bleu, Algarve en orange
    couleurs = {"Lisbonne": "#257de0", "Algarve": "#f47230"}
    st.line_chart(ca_mois, color=[couleurs[h] for h in ca_mois.columns])
with g2:
    st.subheader("Taux d'annulation selon le délai de réservation (%)")
    classes = pd.cut(selection["delai_reservation"], [-1, 7, 30, 90, 180, 365, 800],
                     labels=["0-7 j", "8-30 j", "31-90 j", "91-180 j", "181-365 j", "> 365 j"])
    taux_delai = selection.groupby(classes, observed=True)["annulee"].mean() * 100
    st.bar_chart(taux_delai)

# 6. L'outil de prévision
st.header("Prévoir l'annulation d'une réservation")

st.markdown(f"Modèle : régression logistique entraînée sur les arrivées avant 2017, "
            f"testée sur les {fr(len(y_test))} arrivées de 2017.")
# La qualité générale du modèle
m1, m2, m3 = st.columns(3)
m1.metric("Exactitude au seuil 0,5", pc(accuracy_score(y_test, (proba_test >= 0.5).astype(int))))
m2.metric("Référence (personne n'annule)", pc((y_test == 0).mean()))
# AUC : qualité du modèle tous seuils confondus (0,5 = hasard, 1 = parfait)
m3.metric("AUC (tous seuils)", fr(roc_auc_score(y_test, proba_test), 2))

# Les deux seuils recommandés en 3.7 : 0,7 pour la surréservation, 0,4 pour la relance
prevision_test = (proba_test >= SEUIL_SURRESERVATION).astype(int)
prevision_relance = (proba_test >= SEUIL_RELANCE).astype(int)
s1, s2, s3, s4 = st.columns(4)
s1.metric("Précision · seuil 0,7 (surréservation)", pc(precision_score(y_test, prevision_test)))
s2.metric("Rappel · seuil 0,7", pc(recall_score(y_test, prevision_test)))
s3.metric("Précision · seuil 0,4 (relance)", pc(precision_score(y_test, prevision_relance)))
s4.metric("Rappel · seuil 0,4", pc(recall_score(y_test, prevision_relance)))
vn, fp, fn, vp = confusion_matrix(y_test, prevision_test).ravel()
fp_relance = confusion_matrix(y_test, prevision_relance).ravel()[1]
st.caption(f"Sur les {fr(len(y_test))} réservations de 2017 : {fr(fp)} fausses alertes au seuil de 0,7, "
           f"et {fr(fp_relance)} relances inutiles au seuil de 0,4.")

# Courbe ROC : rappel et taux de fausses alertes pour tous les seuils possibles
with st.expander("Voir la courbe ROC du modèle"):
    taux_fp, taux_vp, _ = roc_curve(y_test, proba_test)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(taux_fp, taux_vp, color="#257de0", linewidth=2,
            label=f"Notre modèle (AUC = {fr(roc_auc_score(y_test, proba_test), 2)})")
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", label="Hasard (AUC = 0,5)")
    # On place nos seuils sur la courbe
    for s in [0.4, 0.5, 0.7]:
        prevu = proba_test >= s
        x = (prevu & (y_test == 0)).sum() / (y_test == 0).sum()    # taux de fausses alertes
        yv = (prevu & (y_test == 1)).sum() / (y_test == 1).sum()   # rappel
        ax.plot(x, yv, "o", color="#f47230")
        ax.annotate(f"seuil {s}".replace(".", ","), (x, yv), textcoords="offset points", xytext=(8, -12))
    ax.set_xlabel("Taux de fausses alertes (part des non-annulées signalées)")
    ax.set_ylabel("Rappel (part des annulations trouvées)")
    ax.grid(color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    st.pyplot(fig)
    st.caption("Chaque point de la courbe correspond à un seuil. Plus la courbe monte vite vers le haut, "
               "meilleur est le modèle ; la diagonale correspond à un tirage au hasard.")

with st.form("reservation"):
    st.markdown("**Caractéristiques de la réservation** (connues le jour de la réservation)")
    f1, f2, f3 = st.columns(3)
    hotel = f1.selectbox("Hôtel", ["Lisbonne", "Algarve"])
    mois = f1.selectbox("Mois d'arrivée", list(range(1, 13)))
    delai = f1.number_input("Délai avant l'arrivée (jours)", 0, 800, 60)
    nuits = f1.number_input("Nuits", 0, 70, 3)
    adultes = f2.number_input("Adultes", 1, 60, 2)
    enfants = f2.number_input("Enfants", 0, 10, 0)
    segment = f2.selectbox("Segment", sorted(propres["segment"].unique()))
    type_client = f2.selectbox("Type de client", sorted(propres["type_client"].unique()))
    depot = f3.selectbox("Dépôt", ["Sans dépôt", "Remboursable", "Non remboursable"])
    prix = f3.number_input("Prix moyen d'une nuit (€)", 0.0, 1000.0, 100.0)
    demandes = f3.number_input("Demandes spéciales", 0, 5, 0)
    habitue = f3.checkbox("Client habitué")
    annulations_prec = f3.number_input("Annulations précédentes du client", 0, 30, 0)
    envoyer = st.form_submit_button("Calculer le risque")

if envoyer:
    reservation = pd.DataFrame([{
        "hotel": hotel, "mois": mois, "delai_reservation": delai, "nuits": nuits,
        "adultes": adultes, "enfants": enfants, "segment": segment, "type_client": type_client,
        "client_habitue": int(habitue), "annulations_precedentes": annulations_prec,
        "depot": depot, "prix_nuit": prix, "demandes_speciales": demandes,
    }])
    # Mêmes variables indicatrices que pour l'entraînement ; les modalités absentes valent 0
    x = pd.get_dummies(reservation, columns=QUALITATIVES, dtype=int)
    x = x.reindex(columns=colonnes_X, fill_value=0)
    proba = modele.predict_proba(x)[0, 1]

    st.metric("Probabilité d'annulation", pc(proba))
    if proba >= SEUIL_SURRESERVATION:
        st.error("Risque élevé (seuil 0,7) : la chambre peut être prise en compte pour une surréservation prudente.")
    elif proba >= SEUIL_RELANCE:
        st.warning("Risque moyen (seuil 0,4) : relancer le client pour qu'il confirme son séjour.")
    else:
        st.success("Risque faible : aucune action particulière.")

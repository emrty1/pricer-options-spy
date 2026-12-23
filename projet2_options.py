# =============================================================================
# PROJET 2 : Pricer d'options, Greeks, volatilité implicite et delta hedging
# =============================================================================
# Dans VS Code, chaque bloc commençant par "# %%" est une cellule :
# cliquez sur "Run Cell" au-dessus du bloc (ou Maj + Entrée).
# Bibliothèques nécessaires (une fois, dans une cellule) :
#   %pip install yfinance pandas numpy scipy matplotlib
# =============================================================================

# %% [1] Imports et paramètres
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
from pathlib import Path

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

DOSSIER_IMAGES = Path("images")
DOSSIER_IMAGES.mkdir(exist_ok=True)
np.random.seed(42)

# Option de référence pour la partie théorique
S0 = 100.0       # prix du sous-jacent
K = 100.0        # prix d'exercice (strike) : option "à la monnaie"
T = 0.5          # maturité en années (6 mois)
R = 0.03         # taux sans risque annuel
Q = 0.0          # taux de dividende annuel
SIGMA = 0.20     # volatilité annuelle

# Données réelles : options sur le SPY (ETF qui réplique le S&P 500)
TICKER = "SPY"
TAUX_REEL = 0.04       # taux des bons du Trésor US à 3 mois, à mettre à jour
DIVIDENDE_REEL = 0.012 # rendement du dividende du SPY, environ 1,2 %


# %% [2] Formule de Black-Scholes et Greeks
def d1_d2(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_prix(S, K, T, r, q, sigma, type_option="call"):
    """Prix d'une option européenne selon Black-Scholes (avec dividende continu q)."""
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    if type_option == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S, K, T, r, q, sigma, type_option="call"):
    """Sensibilités du prix de l'option.
    Vega et rho : pour 1 point de pourcentage. Theta : par jour calendaire."""
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    densite = norm.pdf(d1)
    gamma = np.exp(-q * T) * densite / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * densite * np.sqrt(T) / 100
    erosion = -S * np.exp(-q * T) * densite * sigma / (2 * np.sqrt(T))
    if type_option == "call":
        delta = np.exp(-q * T) * norm.cdf(d1)
        theta = erosion - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S * np.exp(-q * T) * norm.cdf(d1)
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1)
        theta = erosion + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
    return {"Delta": delta, "Gamma": gamma, "Vega": vega, "Theta": theta / 365, "Rho": rho}


resultats = pd.DataFrame({
    t: {"Prix": bs_prix(S0, K, T, R, Q, SIGMA, t), **bs_greeks(S0, K, T, R, Q, SIGMA, t)}
    for t in ["call", "put"]
})
print(f"Option : S = {S0}, K = {K}, T = {T} an, r = {R:.0%}, sigma = {SIGMA:.0%}\n")
print(resultats.round(4))

# Vérification : parité call-put  C - P = S e^(-qT) - K e^(-rT)
gauche = resultats.loc["Prix", "call"] - resultats.loc["Prix", "put"]
droite = S0 * np.exp(-Q * T) - K * np.exp(-R * T)
print(f"\nParité call-put : C - P = {gauche:.6f} | S e^(-qT) - K e^(-rT) = {droite:.6f}")


# %% [3] Modèle binomial (Cox-Ross-Rubinstein) : convergence et options américaines
def binomial(S, K, T, r, q, sigma, n, type_option="call", americaine=False):
    """Prix par arbre binomial à n étapes. Option américaine : exercice
    anticipé possible à chaque nœud."""
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)     # probabilité risque-neutre
    actualisation = np.exp(-r * dt)

    j = np.arange(n + 1)                         # nombre de baisses
    prix_finaux = S * u ** (n - j) * d ** j
    signe = 1 if type_option == "call" else -1
    valeurs = np.maximum(signe * (prix_finaux - K), 0)

    for i in range(n - 1, -1, -1):               # on remonte l'arbre
        valeurs = actualisation * (p * valeurs[:-1] + (1 - p) * valeurs[1:])
        if americaine:
            j = np.arange(i + 1)
            prix_noeuds = S * u ** (i - j) * d ** j
            valeurs = np.maximum(valeurs, signe * (prix_noeuds - K))
    return valeurs[0]


etapes = np.arange(10, 501, 5)
prix_binomiaux = [binomial(S0, K, T, R, Q, SIGMA, n, "call") for n in etapes]
prix_bs_call = bs_prix(S0, K, T, R, Q, SIGMA, "call")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(etapes, prix_binomiaux, color="grey", label="Arbre binomial")
ax.axhline(prix_bs_call, color="red", ls="--", label=f"Black-Scholes ({prix_bs_call:.4f})")
ax.set_xlabel("Nombre d'étapes de l'arbre")
ax.set_ylabel("Prix du call")
ax.set_title("Convergence du modèle binomial vers Black-Scholes")
ax.legend()
plt.tight_layout()
plt.savefig(DOSSIER_IMAGES / "convergence_binomial.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Écart avec Black-Scholes à 500 étapes : {abs(prix_binomiaux[-1] - prix_bs_call):.5f}")

# Put américain contre put européen : la prime d'exercice anticipé
put_euro = binomial(S0, K, T, R, Q, SIGMA, 500, "put", americaine=False)
put_us = binomial(S0, K, T, R, Q, SIGMA, 500, "put", americaine=True)
call_euro = binomial(S0, K, T, R, Q, SIGMA, 500, "call", americaine=False)
call_us = binomial(S0, K, T, R, Q, SIGMA, 500, "call", americaine=True)
print(f"\nPut  européen : {put_euro:.4f} | américain : {put_us:.4f} | prime d'exercice anticipé : {put_us - put_euro:.4f}")
print(f"Call européen : {call_euro:.4f} | américain : {call_us:.4f} | prime d'exercice anticipé : {call_us - call_euro:.4f}")


# %% [4] Méthode de Monte Carlo
def monte_carlo(S, K, T, r, q, sigma, n, type_option="call"):
    """Simule n prix finaux du sous-jacent sous la probabilité risque-neutre,
    puis actualise le gain moyen. Renvoie le prix et la demi-largeur
    de l'intervalle de confiance à 95 %."""
    z = np.random.standard_normal(n)
    prix_finaux = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    signe = 1 if type_option == "call" else -1
    gains = np.exp(-r * T) * np.maximum(signe * (prix_finaux - K), 0)
    return gains.mean(), 1.96 * gains.std() / np.sqrt(n)


tailles = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000]
lignes = []
for n in tailles:
    prix, marge = monte_carlo(S0, K, T, R, Q, SIGMA, n, "call")
    lignes.append({"Simulations": n, "Prix": prix, "Marge à 95 %": marge,
                   "Écart avec BS": prix - prix_bs_call})
mc = pd.DataFrame(lignes).set_index("Simulations")
print(mc.round(4))

fig, ax = plt.subplots(figsize=(10, 4))
ax.errorbar(mc.index, mc["Prix"], yerr=mc["Marge à 95 %"], fmt="o", color="grey",
            capsize=4, label="Monte Carlo (intervalle à 95 %)")
ax.axhline(prix_bs_call, color="red", ls="--", label="Black-Scholes")
ax.set_xscale("log")
ax.set_xlabel("Nombre de simulations (échelle logarithmique)")
ax.set_ylabel("Prix du call")
ax.set_title("Monte Carlo : la précision s'améliore en racine du nombre de simulations")
ax.legend()
plt.tight_layout()
plt.savefig(DOSSIER_IMAGES / "convergence_monte_carlo.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [5] Les Greeks en fonction du prix du sous-jacent
spots = np.linspace(60, 140, 300)
maturites = {"1 mois": 1 / 12, "6 mois": 0.5, "1 an": 1.0}
couleurs = {"1 mois": "#08306b", "6 mois": "#4292c6", "1 an": "#9ecae1"}

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for nom, t in maturites.items():
    g = bs_greeks(spots, K, t, R, Q, SIGMA, "call")
    for ax, grec in zip(axes.flat, ["Delta", "Gamma", "Vega", "Theta"]):
        ax.plot(spots, g[grec], color=couleurs[nom], label=nom)
        ax.set_title(grec)
        ax.axvline(K, color="grey", lw=0.5, ls=":")
for ax in axes.flat:
    ax.set_xlabel("Prix du sous-jacent (strike = 100)")
axes[0, 0].legend(title="Maturité")
fig.suptitle("Greeks d'un call selon le prix du sous-jacent et la maturité")
plt.tight_layout()
plt.savefig(DOSSIER_IMAGES / "greeks.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [6] Volatilité implicite sur données réelles : le smile du SPY
def vol_implicite(prix, S, K, T, r, q, type_option):
    """Volatilité qui égalise le prix de Black-Scholes et le prix de marché
    (résolution numérique par la méthode de Brent)."""
    try:
        return brentq(lambda s: bs_prix(S, K, T, r, q, s, type_option) - prix, 1e-4, 5.0)
    except ValueError:      # prix incompatible avec Black-Scholes (hors bornes d'arbitrage)
        return np.nan


actif = yf.Ticker(TICKER)
spot = actif.history(period="5d")["Close"].iloc[-1]
aujourdhui = pd.Timestamp.today().normalize()
print(f"{TICKER} : {spot:.2f} $ au {aujourdhui:%d/%m/%Y}")


def charger_options(echeance):
    """Options hors de la monnaie (puts sous le spot, calls au-dessus)
    pour une échéance, avec leur volatilité implicite."""
    chaine = actif.option_chain(echeance)
    t = (pd.Timestamp(echeance) - aujourdhui).days / 365
    puts = chaine.puts[chaine.puts["strike"] < spot].assign(type="put")
    calls = chaine.calls[chaine.calls["strike"] >= spot].assign(type="call")
    df = pd.concat([puts, calls], ignore_index=True)   # index unique

    # Prix = milieu de la fourchette achat-vente ; dernier prix si la fourchette est vide
    cotation = (df["bid"] > 0) & (df["ask"] > 0)
    df["prix"] = np.where(cotation, (df["bid"] + df["ask"]) / 2, df["lastPrice"])
    df["moneyness"] = df["strike"] / spot
    df["T"] = t
    df["echeance"] = echeance
    df = df[(df["moneyness"].between(0.8, 1.2)) & (df["prix"] > 0.05)].copy()

    df["vol_implicite"] = [
        vol_implicite(p, spot, k, t, TAUX_REEL, DIVIDENDE_REEL, ty)
        for p, k, ty in zip(df["prix"], df["strike"], df["type"])
    ]
    return df[["echeance", "strike", "moneyness", "T", "type", "prix", "vol_implicite"]].dropna()


# Échéance la plus proche de 1 mois disposant de données exploitables
echeances = pd.Series(pd.to_datetime(actif.options), index=actif.options)
jours = (echeances - aujourdhui).dt.days
for echeance_smile in (jours - 30).abs().sort_values().index[:6]:
    smile = charger_options(echeance_smile)
    if len(smile) >= 10:
        break
    print(f"Échéance {echeance_smile} ignorée : {len(smile)} option(s) exploitable(s)")
else:
    raise ValueError("Aucune échéance proche d'un mois n'a de prix exploitables : "
                     "relancez pendant la séance de la bourse américaine (15h30-22h, heure de Paris).")

fig, ax = plt.subplots(figsize=(10, 5))
for ty, couleur in [("put", "#b2182b"), ("call", "#2166ac")]:
    part = smile[smile["type"] == ty]
    ax.plot(part["strike"], part["vol_implicite"] * 100, "o", ms=4, color=couleur,
            label=f"{ty}s hors de la monnaie")
ax.axvline(spot, color="grey", ls="--", label=f"Spot ({spot:.0f} $)")
ax.set_xlabel("Prix d'exercice ($)")
ax.set_ylabel("Volatilité implicite (%)")
ax.set_title(f"Smile de volatilité du {TICKER}, échéance {echeance_smile} ({jours[echeance_smile]} jours)")
ax.legend()
plt.tight_layout()
plt.savefig(DOSSIER_IMAGES / "smile.png", dpi=150, bbox_inches="tight")
plt.show()

vi_atm = smile.loc[(smile["moneyness"] - 1).abs().idxmin(), "vol_implicite"]
vi_put_90 = smile.loc[(smile["moneyness"] - 0.9).abs().idxmin(), "vol_implicite"]
vi_call_110 = smile.loc[(smile["moneyness"] - 1.1).abs().idxmin(), "vol_implicite"]
print(f"Volatilité implicite à la monnaie    : {vi_atm:.1%}")
print(f"Volatilité implicite strike 90 % spot : {vi_put_90:.1%}")
print(f"Volatilité implicite strike 110 % spot: {vi_call_110:.1%}")


# %% [7] Nappe de volatilité : plusieurs maturités
candidates = jours[(jours >= 14) & (jours <= 400)]
choix = candidates.index[np.unique(np.linspace(0, len(candidates) - 1, 6).astype(int))]
nappe = pd.concat([charger_options(e) for e in choix], ignore_index=True)
choix = [e for e in choix if (nappe["echeance"] == e).sum() >= 10]   # écarte les échéances sans données

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
teintes = plt.cm.Blues(np.linspace(0.35, 1, len(choix)))
for e, teinte in zip(choix, teintes):
    part = nappe[nappe["echeance"] == e].sort_values("moneyness")
    axes[0].plot(part["moneyness"] * 100, part["vol_implicite"] * 100, color=teinte,
                 label=f"{jours[e]} jours")
axes[0].set_xlabel("Prix d'exercice en % du spot")
axes[0].set_ylabel("Volatilité implicite (%)")
axes[0].set_title("Smile par maturité")
axes[0].legend(title="Maturité")

# Structure par terme : volatilité implicite à la monnaie selon la maturité
atm = nappe.loc[nappe.assign(ecart=(nappe["moneyness"] - 1).abs()).groupby("T")["ecart"].idxmin()].sort_values("T")
axes[1].plot(atm["T"] * 365, atm["vol_implicite"] * 100, "o-", color="#2166ac")
axes[1].set_xlabel("Maturité (jours)")
axes[1].set_ylabel("Volatilité implicite à la monnaie (%)")
axes[1].set_title("Structure par terme de la volatilité")

fig.suptitle(f"Nappe de volatilité implicite du {TICKER}")
plt.tight_layout()
plt.savefig(DOSSIER_IMAGES / "nappe_volatilite.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [8] Delta hedging : un vendeur de call se couvre
def delta_call(S, K, T, r, sigma):
    return norm.cdf(d1_d2(S, K, T, r, 0.0, sigma)[0])


def couverture(S0, K, T, r, vol_vendue, vol_reelle, n_pas, frequence, n_chemins):
    """Le trader vend un call au prix Black-Scholes calculé avec vol_vendue,
    puis achète delta actions et réajuste toutes les `frequence` étapes.
    Le marché évolue avec vol_reelle. Renvoie le P&L final de chaque scénario."""
    dt = T / n_pas
    z = np.random.standard_normal((n_chemins, n_pas))
    trajectoires = S0 * np.exp(np.cumsum((r - 0.5 * vol_reelle**2) * dt
                                         + vol_reelle * np.sqrt(dt) * z, axis=1))
    trajectoires = np.hstack([np.full((n_chemins, 1), S0), trajectoires])

    prime = bs_prix(S0, K, T, r, 0.0, vol_vendue, "call")
    delta = np.full(n_chemins, delta_call(S0, K, T, r, vol_vendue))
    cash = prime - delta * S0                     # prime encaissée, actions achetées

    for i in range(1, n_pas + 1):
        cash = cash * np.exp(r * dt)              # le cash rapporte le taux sans risque
        if i < n_pas and i % frequence == 0:      # réajustement de la couverture
            nouveau = delta_call(trajectoires[:, i], K, T - i * dt, r, vol_vendue)
            cash -= (nouveau - delta) * trajectoires[:, i]
            delta = nouveau

    gain_acheteur = np.maximum(trajectoires[:, -1] - K, 0)
    return cash + delta * trajectoires[:, -1] - gain_acheteur, prime


# Expérience A : effet de la fréquence de réajustement (vol vendue = vol réelle = 20 %)
N_PAS, T_COUV, N_CHEMINS = 63, 0.25, 10_000      # 3 mois, un pas par jour de bourse
frequences = {"Quotidienne": 1, "Hebdomadaire": 5, "Mensuelle": 21, "Aucune (delta initial)": 63}

pnl_freq = {}
for nom, f in frequences.items():
    pnl_freq[nom], prime = couverture(S0, K, T_COUV, R, 0.20, 0.20, N_PAS, f, N_CHEMINS)

tableau_a = pd.DataFrame({
    "Réajustements": {n: N_PAS // f - (1 if N_PAS % f == 0 else 0) for n, f in frequences.items()},
    "P&L moyen": {n: p.mean() for n, p in pnl_freq.items()},
    "Écart-type du P&L": {n: p.std() for n, p in pnl_freq.items()},
    "Écart-type en % de la prime": {n: p.std() / prime * 100 for n, p in pnl_freq.items()},
})
print(f"Call vendu : S = K = {S0}, 3 mois, prime = {prime:.2f}\n")
print(tableau_a.round(2))

fig, ax = plt.subplots(figsize=(10, 5))
for (nom, p), teinte in zip(pnl_freq.items(), plt.cm.Blues(np.linspace(1, 0.35, 4))):
    ax.hist(p, bins=100, range=(-6, 6), histtype="step", lw=1.5, color=teinte, label=nom)
ax.axvline(0, color="grey", lw=0.5)
ax.set_xlabel("P&L final du vendeur couvert")
ax.set_ylabel("Nombre de scénarios")
ax.set_title("Plus on réajuste souvent, plus le P&L du vendeur couvert est proche de zéro")
ax.legend(title="Réajustement")
plt.tight_layout()
plt.savefig(DOSSIER_IMAGES / "delta_hedging.png", dpi=150, bbox_inches="tight")
plt.show()


# %% [9] Expérience B : le vendeur gagne si la volatilité réalisée est inférieure à la volatilité vendue
lignes = []
for vol_reelle in [0.10, 0.15, 0.20, 0.25, 0.30]:
    pnl, prime = couverture(S0, K, T_COUV, R, 0.20, vol_reelle, N_PAS, 1, N_CHEMINS)
    lignes.append({"Vol vendue": "20 %", "Vol réalisée": f"{vol_reelle:.0%}",
                   "P&L moyen": pnl.mean(), "P&L en % de la prime": pnl.mean() / prime * 100,
                   "Probabilité de perte": f"{(pnl < 0).mean():.0%}"})
print(pd.DataFrame(lignes).set_index("Vol réalisée").round(2))

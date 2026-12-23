# Pricer d'options, volatilité implicite et delta hedging

Projet de finance de marché en Python : pricing d'options par trois méthodes (Black-Scholes, arbre binomial, Monte Carlo), calcul des Greeks, extraction de la volatilité implicite des options sur le SPY et simulation de la couverture d'un call vendu.

## Principaux résultats

- **Les trois méthodes concordent.** Le call de référence vaut 6,37 ; l'arbre binomial s'en écarte de 0,003 à 500 étapes et Monte Carlo de 0,004 à 100 000 simulations. La parité call-put est vérifiée à six décimales.
- **L'exercice anticipé n'a de valeur que pour le put.** Le put américain vaut 0,13 de plus que le put européen ; sans dividende, le call américain vaut le prix du call européen.
- **Le SPY présente un skew marqué.** Volatilité implicite de 25,0 % pour un strike à 90 % du spot, contre 14,0 % à la monnaie : les investisseurs paient cher la protection contre une baisse.
- **La couverture réduit le risque en racine du nombre de réajustements.** L'écart-type du P&L d'un call vendu passe de 69 % de la prime sans réajustement à 10 % avec une couverture quotidienne.
- **Un vendeur couvert parie sur la volatilité.** Vendu à 20 %, le call rapporte 23 % de la prime si la volatilité réalisée est de 15 %, et en coûte 23 % si elle est de 25 %.

## Pricing et Greeks

Option de référence : S = 100, K = 100, 6 mois, taux 3 %, volatilité 20 %.

| | Call | Put |
| --- | --- | --- |
| Prix | 6,3710 | 4,8822 |
| Delta | 0,5702 | −0,4298 |
| Gamma | 0,0278 | 0,0278 |
| Vega (1 point) | 0,2777 | 0,2777 |
| Theta (par jour) | −0,0194 | −0,0113 |

![Convergence du modèle binomial](images/convergence_binomial.png)

![Convergence de Monte Carlo](images/convergence_monte_carlo.png)

![Greeks](images/greeks.png)

## Volatilité implicite du SPY

Volatilité implicite calculée par inversion de Black-Scholes (méthode de Brent) sur les options hors de la monnaie. Prix de clôture du 18/12/2026, spot 727,39 $, échéance d'environ un mois.

| Strike | Volatilité implicite |
| --- | --- |
| 90 % du spot | 25,0 % |
| À la monnaie | 14,0 % |
| 110 % du spot | 13,6 % |

![Nappe de volatilité](images/nappe_volatilite.png)

## Delta hedging

Un call à la monnaie de 3 mois est vendu au prix de Black-Scholes, puis couvert en delta ; 10 000 scénarios simulés.

| Réajustement | Écart-type du P&L en % de la prime |
| --- | --- |
| Quotidien | 10 % |
| Hebdomadaire | 21 % |
| Mensuel | 42 % |
| Aucun | 69 % |

![Delta hedging](images/delta_hedging.png)

| Volatilité réalisée (vendue à 20 %) | P&L moyen en % de la prime | Probabilité de perte |
| --- | --- | --- |
| 10 % | +46 % | 0 % |
| 15 % | +23 % | 0 % |
| 20 % | 0 % | 49 % |
| 25 % | −23 % | 98 % |
| 30 % | −46 % | 100 % |

## Limites et pistes d'amélioration

- Volatilité constante dans Black-Scholes : modèles de Heston ou de Dupire pour reproduire le skew.
- Options SPY américaines pricées comme européennes : inverser l'arbre binomial américain.
- Couverture sans coûts de transaction : chercher la fréquence de réajustement optimale.
- Monte Carlo simple : variables antithétiques ou variable de contrôle.

## Lancer le projet

```bash
pip install -r requirements.txt
```

Le code est découpé en cellules (`# %%`) exécutables une à une dans VS Code. Les cellules 6 et 7 téléchargent les prix d'options en direct : les lancer pendant la séance de la bourse américaine.

## Remarque

Le code a été écrit avec l'aide d'une IA. La démarche, la vérification des résultats et leur interprétation sont personnelles.

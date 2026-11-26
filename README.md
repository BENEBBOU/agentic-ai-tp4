# TP4 - Architecture Transformer

Notebook : [`TP4_Architecture_Transformer.ipynb`](TP4_Architecture_Transformer.ipynb)

**Partie 1**
- Série temporelle $\sin(x)$ (200 valeurs, séquences de 10) : **RNN**, **LSTM** et **Transformer** (projection, embedding de position, attention multi-têtes, Add & Norm, feed-forward), avec comparaison des trois.
- **GPT-2** : génération de texte (glouton et échantillonnage, distribution du prochain token).
- **BERT** multilingue : prédiction du mot masqué (« Rabat est la [MASK] du Maroc »).

**Partie 2 - Exercices**
1. **EnergyTransformer** : prévision horaire de la consommation électrique (UCI), comparée aux références « persistance » et « journalière », avec un essai sur une fenêtre de 168 h.
2. **Mini-GPT** caractère par caractère : bloc pré-LN, attention causale, test de causalité, températures, expérience sans masque.
3. **Mini-BERT** : masquage 80/10/10, masque de padding, perte sur les positions sélectionnées, test d'invariance au padding.

Les réponses aux questions s'appuient sur les résultats mesurés.

## Exécution

```bash
uv sync
uv run jupyter lab
```

Le jeu de données UCI (≈ 130 Mo décompressé) et le corpus du mini-GPT sont téléchargés automatiquement. Sur CPU, l'expérience 168 h prend environ 20 minutes (`LANCER_168 = False` pour la sauter).

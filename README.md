# Banking77 Intent Router — Routage automatique de requêtes clients par intention

**Projet MLDL M2 — MIA5 26.1**
**Groupe :** Maxime, Loan, Emilien
**Secteur :** Banque & relation client

Un service qui lit une requête client en langage naturel (ex. *"I am still waiting on my card?"*) et la
route automatiquement vers la bonne catégorie de traitement, parmi **77 intentions bancaires fines**
(carte perdue, virement en attente, frais contestés, etc.), pour accélérer le triage du service client.

Ce README documente les **décisions** prises sur le projet (modèle, données, métrique) et pas seulement
le "comment faire tourner le code" — voir la section [Justification des choix](#justification-des-choix)
pour le détail de chaque arbitrage.

---

## Résultats

Le modèle final est comparé à deux baselines, évaluées sur le même split de validation, puis
réévaluées sur le test set officiel (jamais vu pendant l'entraînement) :

| Modèle | Accuracy | F1 macro |
|---|---|---|
| Classe majoritaire (plancher) | 1.83 % | 0.05 % |
| TF-IDF + régression logistique | 76.33 % | 74.79 % |
| **DistilBERT + LoRA (test set)** | **77.76 %** | **76.97 %** |

Le modèle LoRA dépasse la baseline TF-IDF de ~2 points sur les deux métriques, pour un coût
d'entraînement resté minime (~54 secondes sur un GPU T4 Colab, 6 époques).

Le rapport de classification détaillé (précision/rappel par intention) montre que les intentions les
moins bien reconnues sont surtout celles qui se recoupent sémantiquement avec d'autres
(ex. `verify_my_identity` / `why_verify_identity` / `unable_to_verify_identity`, ou
`virtual_card_not_working` confondu avec des intentions cartes voisines) — cohérent avec le fait que le
jeu de données regroupe volontairement des intentions très proches pour tester la finesse du
classifieur. L'interprétation complète (matrice de confusion, quelles paires d'intentions se confondent
et pourquoi) est détaillée dans le notebook, section 9-10.

---

## Justification des choix

### Pourquoi LoRA plutôt qu'un full fine-tuning ?

- **Budget GPU serré** : le projet tourne sur un GPU T4 (Colab, gratuit/partagé), avec un temps de
  session limité. LoRA n'entraîne que les adaptateurs de bas rang injectés sur les projections
  d'attention (`q_lin`, `v_lin`) plus la tête de classification, soit **797 261 paramètres
  entraînables sur 67 809 946 (≈ 1.18 %)** du modèle complet. L'entraînement (6 époques) prend
  ~54 secondes.
- **Volume de données limité** : pour tenir le budget temps, le train a été sous-échantillonné à 4 000
  exemples (voir plus bas), soit ~44 exemples par intention en moyenne sur 77 classes. Avec aussi peu
  d'exemples par classe, ré-entraîner l'intégralité des 67M paramètres de l'encoder augmente le risque
  de sur-apprentissage et de perte des connaissances générales apprises au pré-entraînement, sans
  garantie de gain — LoRA, en gelant l'essentiel du réseau, limite ce risque.
- **Coût de stockage et de déploiement** : seul l'adaptateur est sauvegardé (`banking77-lora-adapter/`,
  **~3.2 Mo** en `safetensors`), pas le modèle de base complet (~268 Mo). Le service (`app.py`)
  télécharge/charge le DistilBERT de base une fois, puis applique l'adaptateur par-dessus
  (`PeftModel.from_pretrained`) — un gain concret pour le versioning et la distribution du modèle.
- **Limite assumée** : nous n'avons pas fait tourner de full fine-tuning en comparaison directe (temps
  Colab oblige) — l'arbitrage LoRA repose donc sur le budget disponible et la littérature (LoRA
  atteint typiquement des performances proches du full fine-tuning à fraction de coût), pas sur une
  mesure empirique interne.

### Pourquoi DistilBERT ?

- **Taille adaptée au contrainte GPU/temps** : DistilBERT est une version distillée de BERT-base
  (~40 % de paramètres en moins, ~60 % plus rapide en inférence, tout en conservant l'essentiel de la
  compréhension du langage). Combiné à LoRA, il tient confortablement sur un T4 et permet des itérations
  rapides.
- **Suffisant pour la tâche** : les requêtes de banking77 sont des phrases courtes et un seul domaine
  (relation client bancaire) — un encoder plus gros (BERT-base, RoBERTa) aurait ajouté du coût sans
  bénéfice évident vu le volume de données d'entraînement disponible.
- **Écosystème mature** : support natif dans `transformers`/`peft`, tokenizer standard, aucune
  configuration exotique nécessaire pour brancher une tête de classification à 77 sorties.

### Pourquoi ce découpage train / validation / test ?

- **Test = split officiel du dataset, intouché jusqu'à l'évaluation finale** (3 076 exemples). Ne
  jamais l'utiliser pendant l'entraînement ou le réglage des hyperparamètres évite toute fuite et
  garantit que le score final reflète une vraie généralisation.
- **Validation découpée nous-mêmes à partir du train officiel** (600 exemples, 15 % du train
  sous-échantillonné), car le dataset ne fournit qu'un split train/test — pas de split validation
  natif. Elle sert à suivre l'entraînement (loss, accuracy, F1 macro par époque) sans toucher au test.
- **Stratification par label** sur le split train/validation : la distribution des 77 intentions dans
  le train est déséquilibrée (de 35 à 187 exemples par classe) ; sans stratification, un split
  aléatoire risquait de sous-représenter voire d'éliminer les classes rares de la validation, rendant
  le suivi de l'entraînement peu fiable sur ces classes.
- **Sous-échantillonnage assumé du train** (9 993 → 4 000 exemples, toujours stratifié) pour tenir dans
  le budget temps Colab T4. `N_TRAIN_MAX` est un paramètre explicite dans le notebook — le remettre à
  `None` permet de ré-entraîner sur l'intégralité du train si le temps GPU le permet.

### Pourquoi le F1 macro comme métrique de référence ?

La distribution des 77 intentions dans le train est déséquilibrée (classe la plus fréquente : 187
exemples, la plus rare : 35). Avec un tel déséquilibre, l'accuracy globale peut masquer un modèle qui
ignore les intentions rares : un classifieur qui prédirait toujours l'intention la plus fréquente
obtiendrait déjà ~1.8 % d'accuracy... et 0.05 % de F1 macro, ce qui révèle immédiatement qu'il n'a rien
appris (c'est exactement notre baseline "classe majoritaire").

Le **F1 macro** calcule le F1 par classe puis fait une moyenne non pondérée sur les 77 intentions :
chaque intention compte autant qu'une autre, qu'elle représente 35 ou 187 exemples. C'est le choix le
plus pertinent d'un point de vue métier : une intention rare mal routée (ex. carte volée) a un coût
opérationnel qui n'est pas moindre qu'une intention fréquente mal routée — l'accuracy seule ne le
reflèterait pas.

---

## Architecture du modèle

```
DistilBERT-base-uncased (encoder pré-entraîné, gelé)
        │
        ├── Adaptateurs LoRA sur q_lin / v_lin de chaque couche d'attention
        │     r = 8, alpha = 16, dropout = 0.1
        │
        └── Tête de classification (classifier) — entraînée entièrement, 77 sorties
```

Hyperparamètres d'entraînement : `learning_rate=2e-4`, `batch_size=32` (train) / `64` (eval),
`epochs=6`, `weight_decay=0.01`, évaluation à chaque époque (accuracy + F1 macro).

---

## Structure du repo

```
.
├── projet_banking77_lora_RESULTAT.ipynb   # Notebook complet : données, baselines, LoRA, courbes, éval
├── app.py                                 # Service FastAPI (POST /predict)
├── test_api.py                            # Tests de bout en bout (requêtes valides / invalides / 422)
├── banking77-lora-adapter/                # Adaptateur LoRA sauvegardé (poids + tokenizer)
└── requirements.txt                       # Dépendances (entraînement + service)
```

## Données

[`mteb/banking77`](https://huggingface.co/datasets/mteb/banking77) — 13 069 requêtes clients réelles en
anglais (9 993 train / 3 076 test), annotées avec 77 intentions bancaires fines.

## Lancer le service

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Puis ouvrir `http://127.0.0.1:8000/docs` (Swagger) ou tester directement :

```bash
python test_api.py
```

`POST /predict` attend `{"text": "..."}` et renvoie les 3 intentions les plus probables avec leur score.
Un payload malformé (champ manquant, mauvais type) est rejeté en `422` avant d'atteindre le modèle,
grâce au schéma Pydantic (`PredictRequest`).

## Équipe

- **Emilien** — Notebook LoRA (entraînement, évaluation, matrice de confusion), service FastAPI
  (`app.py`), sauvegarde/rechargement de l'adaptateur.
- **Loan** — Tests de l'API (cas valides/invalides, temps de réponse), baselines et interprétation des
  résultats (confusions entre intentions).
- **Maxime** — README, narration des résultats, préparation de la soutenance.

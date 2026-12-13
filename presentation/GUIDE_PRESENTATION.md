# Présentation — Deepfake Adaptive Fusion (MLOps)

**Fichier principal :** `presentation/Deepfake_Adaptive_Fusion_MLOps.pptx`
Format 16:9 (13,33 × 7,5 in), 20 diapositives, thème sombre professionnel,
**notes de l'orateur incluses** pour chaque diapositive.

---

## 1. Comment l'utiliser

| Usage | Comment |
|---|---|
| PowerPoint / Keynote / Google Slides | Ouvrir directement le `.pptx` (aucune police à installer : Segoe UI, remplacée automatiquement par une police système si absente). |
| **Canva** | Canva → *Créer un design* → **Importer un fichier** → déposer le `.pptx`. Canva convertit chaque diapositive en page modifiable (les formes et textes restent éditables, le rendu est très fidèle). |
| Exporter en PDF | Depuis PowerPoint : *Fichier → Exporter → PDF*. |
| Modifier le contenu | Le fichier est généré par `build_presentation.py` (voir §4) : éditer les textes, relancer le script. |

> Les notes de l'orateur ne sont pas visibles à l'écran : dans PowerPoint, onglet
> **Affichage → Mode Présentateur** ; dans Canva, elles peuvent être perdues à l'import
> (le texte de secours est donc aussi résumé dans ce guide, §3).

---

## 2. Structure (20 diapositives)

| # | Diapositive | Message clé |
|---|---|---|
| 01 | Couverture | Deepfake Adaptive Fusion — détecter, puis industrialiser |
| 02 | Sommaire | Le parcours en 6 étapes |
| 03 | Le problème | Classification binaire, score + seuil, jamais une certitude |
| 04 | Objectifs | Performer · Généraliser · Industrialiser · Expliquer |
| 05 | Le modèle | Deux experts (spatial + fréquentiel) et une porte adaptative |
| 06 | Contrat ONNX | 2 entrées / 3 sorties, FFT hors du graphe |
| 07 | Les données | 140k sous-échantillonné, splits officiels, anti-fuite |
| 08 | Entraînement | Recette reproductible pilotée par `params.yaml` |
| 09 | Expériences | R1 → R4 + ablations A1 → A4 : prouver l'apport de la fusion |
| 10 | Évaluation | Métriques, calibration, robustesse JPEG / flou / resize |
| 11 | La plateforme MLOps | Cinq couches, un seul cycle |
| 12 | MLflow :5000 | Le carnet de laboratoire (+ point de transparence) |
| 13 | Serving | Le parcours d'une image jusqu'à la réponse JSON |
| 14 | Monitoring | Prometheus, Grafana, Evidently, prediction logger |
| 15 | Orchestration | Retries Prefect + CI / CD / CT GitHub Actions |
| 16 | Démonstration | Cinq services, cinq rôles, cinq ports |
| 17 | Qualité | Garde-fous : AUC, F1, couverture, parité, INT8 |
| 18 | Limites | Ce que le modèle ne sait pas faire + avertissement |
| 19 | Conclusion | Ce qu'il faut retenir + perspectives |
| 20 | Questions | La phrase à retenir sur les ports |

---

## 3. Fil conducteur pour l'oral (≈ 12–15 min)

- **0:00 – 1:30** — *Diapos 1–3.* La question : *cette image est-elle réelle ou générée ?*
  Insister : on produit un **score**, puis on applique un **seuil**. Ce n'est pas une preuve.
- **1:30 – 4:00** — *Diapos 4–6.* L'idée forte : deux traces différentes (spatiale et
  fréquentielle) → deux réseaux → une **porte adaptative** qui pondère image par image.
  Mentionner le contrat ONNX (2 entrées / 3 sorties) comme choix d'ingénierie assumé.
- **4:00 – 7:00** — *Diapos 7–10.* La rigueur : anti-fuite de données, recette reproductible,
  comparaison R1→R4, ablations. **Ne pas inventer de chiffres** : les métriques réelles sont
  dans `reports/metrics.json` et MLflow.
- **7:00 – 11:00** — *Diapos 11–16.* Le cœur MLOps : Git + DVC, MLflow (5000), FastAPI (8000),
  React (3000), Prometheus (9090), Grafana (3001), Prefect, CI/CD/CT.
  Insister sur la **séparation des rôles** entre les ports.
- **11:00 – 14:00** — *Diapos 17–20.* La maturité : garde-fous, limites assumées,
  règle « jamais la seule preuve d'authenticité », perspectives.

**Phrase de clôture (diapo 20) :**
> « Le port 3000 montre le résultat. Le port 8000 fait le calcul.
> Le port 5000 garde la mémoire des expériences.
> Les ports 9090 et 3001 surveillent la santé du système. »

---

## 4. Régénérer ou personnaliser

```bash
pip install python-pptx
python build_presentation.py          # -> presentation/Deepfake_Adaptive_Fusion_MLOps.pptx
python render_preview.py              # -> presentation/preview/*.png (aperçu de contrôle)
```

- Palette, polices et positions sont centralisées en haut de `build_presentation.py`
  (`BG`, `ACCENT`, `VIOLET`, `GREEN`, `AMBER`, `ROSE`, `FONT`).
- Les notes de l'orateur sont dans les appels `notes(s, "...")`.
- `presentation/preview/planche_1..3.png` = planches de contrôle (4 diapos par image).

---

## 5. Points à ne pas modifier sans vérifier le projet

- `AUC ≥ 0.85` et `F1 ≥ 0.80` sont les seuils de la gate Prefect (`src/orchestration/`).
- La signature ONNX (2 entrées / 3 sorties) est un contrat testé en CI.
- Le dépôt ne contient ni poids ni données : c'est **volontaire** (DVC).
- Le backend charge le fichier ONNX local ; la promotion automatique via le Model Registry
  est une **évolution prévue** — le point de transparence (diapo 12) le dit explicitement.

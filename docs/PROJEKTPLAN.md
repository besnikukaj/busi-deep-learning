# Projektplan – BUSI Deep Learning

**Modul:** Deep Learning (BSc Business AI, FHNW, HS 2026) · **Team:** Sarah Hakimi, Ivan Seidel, Besnik Ukaj
**Abgabe:** Fr, 18.12.2026, 12:00 Uhr (ausgeführtes Notebook mit Outputs bzw. öffentlicher GitHub-/Colab-Link)
**Datensatz:** BUSI – Breast Ultrasound Images (Al-Dhabyani et al., 2020), Track 1.1.2 der Themenliste

---

## 1. Fragestellung

> **Welche Faktoren beeinflussen, wie gut ein CNN Brustultraschallbilder in *normal / benign / malignant* klassifiziert – und schaut das Modell dabei auf die Läsion?**

Teilfragen:

1. **Transfer Learning:** Wie viel bringt ImageNet-Vortraining bei so wenig Bildern? Reicht ein eingefrorener Backbone, oder muss fine-tuned werden? (Strategien aus dem Kurs-Notebook W06)
2. **Eigenes Modell vs. bestehendes:** BUSINet (von Grund auf) vs. ResNet-18; ist BUSINet zu gross?
3. **Training** (Folien Woche 4, Kurs-Notebook W06): AdamW, Cosine-Lernratenplan, max. 40 Epochen, Early Stopping (Patience 8)
auf dem Val-Loss, bestes Modell behalten. Finetuning mit zwei Lernraten (Backbone 1e-4, neuer Kopf 1e-3); bei eingefrorenem
Backbone bleiben die BatchNorm-Schichten im `eval()`-Modus. Resultate pro Experiment auf Google Drive; fertige Experimente
werden beim erneuten Ausführen übersprungen.

**Metriken:** Sensitivität malignant (Hauptmetrik), Spezifität malignant, Balanced Accuracy (Modellvergleich), Konfusionsmatrix;
AUC/ROC nur für das finale Modell auf dem Testset. Baselines «immer benign» und «Zufall» als Untergrenze.
Berichtet wird **Mittelwert ± Std über 5 Folds**.

**Experimente** (pro Experiment genau ein Faktor gegenüber der Referenz E3, E8 gegenüber E1):

| ID | Frage | Variante | Verantwortlich |
|----|--------|----------|----------------|
| E1 | Wie gut ist ein eigenes kleines Netz? | BUSINet (Breite 32, LR 1e-3) | Besnik (Vorschlag) |
| E2 | Reichen ImageNet-Merkmale ohne Anpassung? | ResNet-18 eingefroren (LR 1e-3) | Besnik (Vorschlag) |
| **E3** | **Referenz** | ResNet-18 Finetuning, Backbone-LR 1e-4, Kopf-LR 1e-3, Batch 32, Augmentation, Klassengewichte, 224 px | Besnik (Vorschlag) |
| E4 / E5 | Wie empfindlich ist Finetuning auf die Lernrate? | Backbone-LR 1e-3 / 1e-5 | Sarah (Vorschlag) |
| E6 | Hilft eine kleinere Batchgrösse? | Batch 16 | Sarah (Vorschlag) |
| E7 | Brauchen wir Augmentation? | ohne Augmentation | Sarah (Vorschlag) |
| E8 | Ist BUSINet zu gross für so wenig Daten? | BUSINet Breite 16 | Ivan (Vorschlag) |
| E9 | Helfen Klassengewichte der Sensitivität malignant? | ohne Klassengewichte | Ivan (Vorschlag) |
| E10 | Wie stark täuscht Data Leakage? | naiver Split ohne Duplikatgruppen | Ivan (Vorschlag) |

Bewusst **gestrichen** (keine eigene Frage oder schon in W06 gezeigt): Batch 64, starke Augmentation, breiteres BUSINet,
kleinere Bilder, ResNet ohne Vortraining, EfficientNet.

**Finales Modell:** Auswahl nur anhand der Kreuzvalidierung, dann Ensemble der 5 Fold-Modelle, **eine** Auswertung auf dem Testset (inkl. ROC-Kurve).

**Fehleranalyse:** sicherste Fehlklassifikationen auf dem Testset, manuelle Fehlerkategorien (Text/Messkreuze, kleine Läsion,
untypisches Aussehen, Achselhöhle, fragliches Label).

**Erklärbarkeit:** Grad-CAM mit Captum (`LayerGradCam`, wie in den Kurs-Notebooks) für das finale Modell auf dem Testset.
Quantitativ: Energie in der Läsion vs. Flächenanteil der Läsion.

**Rechenbudget:** 10 Experimente × 5 Folds = 50 Trainings, auf einer Colab-T4 ca. 2–4 min pro Fold
→ insgesamt etwa 2–3 h GPU-Zeit, gut auf drei Personen verteilbar.

## 4. Zeitplan

| Woche | Zeitraum | Meilenstein |
|-------|----------|-------------|
| KW 43 | 19.–25.10. | **21.10. Peer-Feedback** (Kapitel 1–6 stehen); alle führen das Notebook mit `QUICK_RUN = True` aus; Experimente verteilen |
| KW 44 | 26.10.–1.11. | Hauptmodelle E1–E3 trainieren, Lernkurven prüfen |
| KW 45 | 2.–8.11. | **Blockwoche (04.11.)**: Parameterstudien |
| KW 46 | 9.–15.11. | Notebook vereinfacht (neue Experimentliste E1–E10); Quick-Run bei allen; E1–E3 **neu** rechnen |
| KW 47 | 16.–22.11. | E4–E10 rechnen; Resultattabelle + Plots; Interpretation Kap. 8–9; finales Modell wählen, Testset einmal auswerten |
| KW 48 | 23.–29.11. | Fehleranalyse (Kap. 10) und Grad-CAM (Kap. 11) |
| KW 49 | 30.11.–6.12. | ✏️-Texte ausformulieren, Fazit, Limitationen, Journal; Verständnis-Check (`docs/VERSTAENDNIS_CHECK.md`) gemeinsam durchgehen |
| KW 50 | 7.–13.12. | Review in der Gruppe, finaler Durchlauf mit allen Outputs |
| KW 51 | 14.–18.12. | **Abgabe Fr 18.12., 12:00** (Repo öffentlich, Link hochladen) |

## 5. Zusammenarbeit

- **Ein Notebook, ein Split:** Alle arbeiten mit `notebooks/BUSI_Deep_Learning.ipynb`; der Split wird dort mit festem Seed berechnet.
- **Experimente aufteilen:** In Kapitel 9 `RUN_NOW` setzen und im Journal (Kap. 12) eintragen, wer was gerechnet hat. Die Hauptmodelle E1–E3 rechnet eine Person, weil Kapitel 10–11 deren gespeicherte Fold-Modelle brauchen.
- **Resultate zusammenführen:** Drive-Ordner `busi-deep-learning` teilen und bei allen als Verknüpfung in «Meine Ablage» ablegen. Tabellen und Plots lesen dann alle Resultate gemeinsam.
- **Git:** Eine Person pro Notebook gleichzeitig (Gruppenchat: «übernehme Notebook» / «fertig, gepusht»). Notebook immer frisch über den Badge öffnen. Grosse Dateien (Checkpoints, Bilder) nie committen.

## 6. Risiken & Gegenmassnahmen

| Risiko | Gegenmassnahme |
|--------|----------------|
| Colab-Verbindungsabbruch / GPU-Limit | Resultate pro Experiment auf Drive, fertige Experimente werden übersprungen, Experimente auf drei Accounts verteilen |
| Unterschiede durch Zufall statt Faktor | 5-fache Kreuzvalidierung, fixer Split, Streuung berichten |
| Data Leakage durch Duplikate | Gruppierter Split; Ausmass mit E10 gezeigt |
| Label-Rauschen | Konfliktgruppen entfernt; Rest im Bericht thematisieren |
| Shortcut Learning (Text, Caliper, Nadeln) | Grad-CAM quantitativ prüfen, Fehlerkategorien |
| Testset unbewusst zum Tuning genutzt | Finales Modell nur per CV wählen, Testset nur einmal auswerten |
| Drive-Speicher | Modelle nur für die Hauptmodelle E1–E3 speichern (`save_models=True`) |

## 7. Optionale Erweiterungen

- Entscheidungsschwelle für *malignant* auf den Validierungsdaten wählen (Sensitivität vs. Spezifität)
- Segmentierung mit U-Net auf den Masken

## Quellen

- Al-Dhabyani, W., Gomaa, M., Khaled, H. & Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863.
- Pawłowska, A. et al. (2023). *Letter to the Editor. Re: «Dataset of breast ultrasound images».* Data in Brief, 48, 109247.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- Kokhlikyan, N. et al. (2020). *Captum: A unified and generic model interpretability library for PyTorch.* arXiv:2009.07896.

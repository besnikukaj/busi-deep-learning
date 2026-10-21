# Projektplan – BUSI Deep Learning

**Modul:** Deep Learning (BSc Business AI, FHNW, HS 2026) · **Team:** Sarah Hakimi, Ivan Seidel, Besnik Ukaj
**Abgabe:** Fr, 18.12.2026, 12:00 Uhr (ausgeführtes Notebook mit Outputs bzw. öffentlicher GitHub-/Colab-Link)
**Datensatz:** BUSI – Breast Ultrasound Images (Al-Dhabyani et al., 2020), Track 1.1.2 der Themenliste

---

## 1. Fragestellung

> **Welche Faktoren beeinflussen, wie gut ein CNN Brustultraschallbilder in *normal / benign / malignant* klassifiziert – und schaut das Modell dabei auf die Läsion?**

Teilfragen:

1. **Transfer Learning:** Wie viel bringt ImageNet-Vortraining bei so wenig Bildern? Reicht ein eingefrorener Backbone, oder muss fine-tuned werden? (die drei Strategien aus dem Kurs-Notebook W06)
2. **Eigenes Modell vs. bestehendes:** BUSINet (von Grund auf) vs. ResNet-18; Einfluss der Netzwerkbreite.
3. **Training:** Effekt von Lernrate und Batchgrösse.
4. **Data Augmentation:** keine vs. «standard» vs. «strong».
5. **Klassenungleichgewicht:** Verbessern Klassengewichte die Sensitivität für *malignant*?
6. **Sauberer Split:** Wie stark überschätzt ein naiver Split (ohne Duplikatgruppen) die Leistung?
7. **Erklärbarkeit:** Liegt die Grad-CAM-Aufmerksamkeit in der Läsion (gemessen mit den Masken)? Gibt es Shortcuts?

Gemäss Aufgabenstellung ist **nicht** die maximale Genauigkeit das Ziel, sondern der saubere Vergleich und die Interpretation.
Das Notebook folgt Kapitel für Kapitel dem **Bewertungsraster** (Kapitel 1–11, dazu 12 Journal & Fazit).

## 2. Daten & Split

| | |
|---|---|
| Umfang | 780 PNG-Bilder (133 normal, 437 benign, 210 malignant) + Läsionsmasken |
| Quelle im Notebook | Sparse Checkout aus [JissaAanJuby/Breast-Cancer-Multimodal-Analysis](https://github.com/JissaAanJuby/Breast-Cancer-Multimodal-Analysis) (`data/BUSI`), Fallback Kaggle |
| Vorverarbeitung | Graustufen, **Letterbox** auf 256 × 256 (keine Verzerrung), einmalig im RAM |
| Masken | nie Modell-Input, nur für Grad-CAM-Auswertung und Fehleranalyse |

**Duplikat-Audit (bereits durchgeführt):** Perceptual Hash, Hamming-Distanz ≤ 4, transitive Gruppen.
277 Bilder liegen in Duplikatgruppen; **8 Gruppen (18 Bilder) haben widersprüchliche Labels** und werden entfernt
(passt zum publizierten Audit von Pawłowska et al., 2023). Die übrigen Duplikatgruppen bleiben immer im selben Split.

**Split** (fix in [`splits/busi_split.csv`](../splits/busi_split.csv), für alle gleich):

| Teil | Bilder | Verwendung |
|---|---|---|
| Test | 153 | erst ganz am Schluss, **einmal**, mit dem finalen Modell |
| dev (5 Folds à ~122) | 609 | 5-fache Kreuzvalidierung für alle Experimente |
| entfernt | 18 | Konfliktgruppen |

Stratifiziert nach Klasse und gruppiert nach Duplikaten (`StratifiedGroupKFold`, Seed 42).
Zusätzlich gibt es einen **naiven Split** (`fold_naiv`) für die Leakage-Demo: Dort haben 28.6 % der Validierungsbilder ein Duplikat im Training.

## 3. Methodik

**Training:** AdamW, Cosine-Schedule, max. 40 Epochen, Early Stopping (Patience 8) auf dem Val-Loss, Mixed Precision.
Finetuning mit zwei Lernraten (Backbone 1e-4, neuer Kopf 1e-3), bei eingefrorenem Backbone bleiben die BatchNorm-Schichten im
`eval()`-Modus (beides wie im Kurs-Notebook W06). Resultate pro Fold auf Google Drive; fertige Folds werden beim erneuten Ausführen übersprungen.

**Metriken:** Sensitivität malignant (Hauptmetrik), Spezifität malignant, Balanced Accuracy, Macro-F1, AUC malignant vs. Rest, Konfusionsmatrix.
Baselines «immer benign» und «Zufall» als Untergrenze. Berichtet wird **Mittelwert ± Std über 5 Folds**.

**Experimente** (pro Experiment genau ein Faktor gegenüber der Referenz E3):

| ID | Faktor | Variante | Verantwortlich |
|----|--------|----------|----------------|
| E1 | Eigenes Modell | BUSINet (Breite 32, LR 1e-3) | _tbd_ |
| E2 | Transfer Learning | ResNet-18 eingefroren (LR 1e-3) | _tbd_ |
| **E3** | **Referenz** | ResNet-18 Finetuning, Backbone-LR 1e-4, Kopf-LR 1e-3, Batch 32, Aug. «standard», Klassengewichte, 224 px | _tbd_ |
| E4 | Datensplit | naiver Split (Leakage-Demo) | _tbd_ |
| E5 / E6 | Lernrate (Backbone) | 1e-3 / 1e-5 | _tbd_ |
| E7 / E8 | Batchgrösse | 16 / 64 | _tbd_ |
| E9 / E10 | Augmentation | keine / stark | _tbd_ |
| E11 | Klassenungleichgewicht | ohne Klassengewichte | _tbd_ |
| E12 / E13 | Netzwerkgrösse | BUSINet Breite 16 / 64 | _tbd_ |
| E14 | Vortraining | ResNet-18 ohne ImageNet-Gewichte (LR 1e-3) | _tbd_ |

**Finales Modell:** Auswahl nur anhand der Kreuzvalidierung, dann Ensemble der 5 Fold-Modelle, **eine** Auswertung auf dem Testset (inkl. ROC-Kurve).

**Fehleranalyse:** sicherste Fehlklassifikationen (Test + CV), Fehlerrate nach Bildmerkmalen (kleine Läsion, mehrere Läsionen,
Markierungen, Duplikat, Seitenverhältnis), manuelle Fehlerkategorien (Text/Caliper, Biopsienadel, Achselhöhle, fragliches Label).

**Erklärbarkeit:** Grad-CAM mit Captum (`LayerGradCam`, wie in den Kurs-Notebooks). Quantitativ: Energie in der Läsion vs. Flächenanteil
(Faktor vs. Zufall), Vergleich der Hauptmodelle auf den Validierungsbildern, finales Modell auf dem Testset.

**Rechenbudget:** 14 Experimente × 5 Folds = 70 Trainings. Auf einer Colab-T4 mit RAM-Cache und Mixed Precision ca. 1–3 min pro Fold
→ insgesamt etwa 2–3.5 h GPU-Zeit, gut auf drei Personen verteilbar.

## 4. Zeitplan

| Woche | Zeitraum | Meilenstein |
|-------|----------|-------------|
| KW 43 | 19.–25.10. | **21.10. Peer-Feedback** (Kapitel 1–6 stehen); alle führen das Notebook mit `QUICK_RUN = True` aus; Experimente verteilen |
| KW 44 | 26.10.–1.11. | Hauptmodelle E1–E3 trainieren, Lernkurven prüfen |
| KW 45 | 2.–8.11. | **Blockwoche (04.11.)**: Parameterstudien E4–E14 |
| KW 46 | 9.–15.11. | fehlende Experimente nachrechnen; Resultattabelle + Plots; Interpretation Kap. 8–9 |
| KW 47 | 16.–22.11. | finales Modell wählen, Testset einmal auswerten |
| KW 48 | 23.–29.11. | Fehleranalyse (Kap. 10) und Grad-CAM (Kap. 11) |
| KW 49 | 30.11.–6.12. | TODO-Texte ausformulieren, Fazit, Limitationen, Journal |
| KW 50 | 7.–13.12. | Review in der Gruppe, finaler Durchlauf mit allen Outputs |
| KW 51 | 14.–18.12. | **Abgabe Fr 18.12., 12:00** (Repo öffentlich, Link hochladen) |

## 5. Zusammenarbeit

- **Ein Notebook, ein Split:** Alle arbeiten mit `notebooks/BUSI_Deep_Learning.ipynb` und `splits/busi_split.csv`.
- **Experimente aufteilen:** In Kapitel 9 `RUN_NOW` setzen, `RUN_BY` mit dem eigenen Namen füllen. Die Hauptmodelle E1–E3 rechnet eine Person, weil Kapitel 10–11 deren gespeicherte Fold-Modelle brauchen.
- **Resultate zusammenführen:** Drive-Ordner `busi-deep-learning` teilen und bei allen als Verknüpfung in «Meine Ablage» ablegen. Tabellen, Plots und das Log in Kapitel 12 lesen dann alle Resultate gemeinsam.
- **Git:** Eine Person pro Notebook gleichzeitig (Gruppenchat: «übernehme Notebook» / «fertig, gepusht»). Notebook immer frisch über den Badge öffnen. Grosse Dateien (Checkpoints, Bilder) nie committen.

## 6. Risiken & Gegenmassnahmen

| Risiko | Gegenmassnahme |
|--------|----------------|
| Colab-Verbindungsabbruch / GPU-Limit | Resultate pro Fold auf Drive, fertige Folds werden übersprungen, Experimente auf drei Accounts verteilen |
| Unterschiede durch Zufall statt Faktor | 5-fache Kreuzvalidierung, fixer Split, Streuung berichten |
| Data Leakage durch Duplikate | Gruppierter Split; Ausmass mit E4 gezeigt |
| Label-Rauschen | Konfliktgruppen entfernt; Rest im Bericht thematisieren |
| Shortcut Learning (Text, Caliper, Nadeln) | Grad-CAM quantitativ prüfen, Fehlerkategorien |
| Testset unbewusst zum Tuning genutzt | Finales Modell nur per CV wählen, Testset nur einmal auswerten |
| Drive-Speicher | `best.pt` nur für Hauptmodelle behalten (`keep_models=True`) |

## 7. Optionale Erweiterungen

- Entscheidungsschwelle für *malignant* auf den Validierungsdaten wählen (Sensitivität vs. Spezifität)
- Test-Time Augmentation, Label Smoothing
- Segmentierung mit U-Net auf den Masken

## Quellen

- Al-Dhabyani, W., Gomaa, M., Khaled, H. & Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863.
- Pawłowska, A. et al. (2023). *Letter to the Editor. Re: «Dataset of breast ultrasound images».* Data in Brief, 48, 109247.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.

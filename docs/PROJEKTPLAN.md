# Projektplan – BUSI Deep Learning

**Modul:** Deep Learning (FHNW, HS 2026) · **Abgabe:** Fr, 18.12.2026, 12:00 Uhr (Notebook mit Outputs bzw. öffentlicher GitHub-/Colab-Link)
**Datensatz:** BUSI – Breast Ultrasound Images (Al-Dhabyani et al., 2020), Track 1.1.2 der Themenliste

---

## 1. Fragestellung

> **Welche Faktoren beeinflussen, wie gut ein CNN Brustultraschallbilder in *normal / benign / malignant* klassifiziert – und schaut das Modell dabei auf die Läsion?**

Teilfragen:

1. **Transfer Learning:** Wie viel bringt ImageNet-Vortraining bei nur 780 Bildern? Reicht ein eingefrorener Backbone, oder muss fine-tuned werden?
2. **Architektur:** Kleines CNN von Grund auf vs. ResNet18 vs. EfficientNet-B0.
3. **Data Augmentation:** Keine vs. leichte vs. starke Augmentation – Effekt auf Overfitting und Testleistung.
4. **Klassenungleichgewicht:** Verbessern Klassengewichte im Loss den Recall der Minderheitsklassen (v. a. *malignant*)?
5. **Auflösung:** 128 × 128 vs. 224 × 224 Pixel.
6. **Erklärbarkeit:** Liegt die Grad-CAM-Aufmerksamkeit in der Läsion (Vergleich mit den Masken)? Gibt es Shortcuts (Beschriftungen, Messmarker, Bildränder)?

Gemäss Aufgabenstellung ist **nicht** die maximale Genauigkeit das Ziel, sondern der saubere Vergleich und die Interpretation.

## 2. Daten

| | |
|---|---|
| Umfang | 780 PNG-Bilder (133 normal, 437 benign, 210 malignant) + Läsionsmasken |
| Quelle im Notebook | Sparse Checkout aus [JissaAanJuby/Breast-Cancer-Multimodal-Analysis](https://github.com/JissaAanJuby/Breast-Cancer-Multimodal-Analysis) (`data/BUSI`), Fallback Kaggle `aryashah2k/breast-ultrasound-images-dataset` |
| Masken | Werden **nicht** als Input verwendet, nur zur Auswertung von Grad-CAM |
| Bilder im Repo | Nein, werden zur Laufzeit geladen (`data/` ist in `.gitignore`) |

**Datenqualität (bereits geprüft):** Per Perceptual Hash (Hamming-Distanz ≤ 4) wurden **124 Gruppen mit 277 (nahezu) identischen Bildern** gefunden, davon **8 Gruppen mit widersprüchlichen Labels** (z. B. `benign (42)` ≈ `malignant (51)`). Ohne Gegenmassnahme würden Duplikate in Train und Test landen (Data Leakage). Deshalb wird **gruppenweise** gesplittet.

**Split:** 556 / 112 / 112 (Train/Val/Test), stratifiziert nach Klasse, Duplikatgruppen bleiben zusammen, `random_state=42`.
Der Split liegt fix in [`splits/busi_split.csv`](../splits/busi_split.csv) und wird von allen Gruppenmitgliedern verwendet.

## 3. Methodik

**Referenzmodell (E3):** ResNet18 (ImageNet), komplett fine-tuned, leichte Augmentation, gewichtete Cross-Entropy, 224 px, AdamW (lr 3e-4), Cosine Schedule, max. 30 Epochen, Early Stopping (Patience 7) auf Val-Macro-F1.

**Experimente:** Pro Experiment wird **genau ein Faktor** gegenüber der Referenz verändert:

| ID | Faktor | Variante | Verantwortlich |
|----|--------|----------|----------------|
| E0 | Architektur | Kleines CNN (4 Conv-Blöcke) von Grund auf | _tbd_ |
| E1 | Transfer Learning | ResNet18 zufällig initialisiert | _tbd_ |
| E2 | Transfer Learning | ResNet18 eingefroren, nur Kopf trainiert | _tbd_ |
| E3 | **Referenz** | siehe oben | _tbd_ |
| E4 | Augmentation | keine | _tbd_ |
| E5 | Augmentation | stark (RandomResizedCrop, Rotation 20°, Blur) | _tbd_ |
| E6 | Klassenungleichgewicht | ohne Klassengewichte | _tbd_ |
| E7 | Auflösung | 128 × 128 | _tbd_ |
| E8 | Architektur (optional) | EfficientNet-B0 | _tbd_ |

**Seeds:** Jede Variante × 3 Seeds (0, 1, 2) → Mittelwert ± Standardabweichung. Bei 112 Testbildern macht ein einzelnes Bild ≈ 0.9 Prozentpunkte Accuracy aus; Unterschiede kleiner als die Seed-Streuung werden nicht als Effekt interpretiert.

**Metriken:** Macro-F1 (Hauptmetrik), Balanced Accuracy, Recall pro Klasse (Fokus *malignant*), ROC-AUC (one-vs-rest), Konfusionsmatrix.

**Erklärbarkeit:** Grad-CAM auf der letzten Faltungsschicht. Quantitativ: Anteil der CAM-Energie innerhalb der Läsionsmaske vs. Flächenanteil der Maske (Zufalls-Baseline), getrennt nach Klasse und nach richtig/falsch klassifiziert. Qualitativ: Beispielbilder und die „sichersten“ Fehlklassifikationen.

**Rechenbudget:** ResNet18 auf ~560 Bildern: ca. 10–15 s pro Epoche auf einer Colab-T4 → 27 Runs (9 × 3 Seeds) in ca. 1.5–2.5 h GPU-Zeit. Checkpoints jede Epoche auf Google Drive; abgeschlossene Runs werden beim erneuten Ausführen übersprungen.

## 4. Zeitplan

| Woche | Zeitraum | Meilenstein |
|-------|----------|-------------|
| KW 43 | 19.–25.10. | Repo + Colab-Setup, alle können das Notebook mit `QUICK_RUN = True` ausführen; EDA anschauen |
| KW 44 | 26.10.–1.11. | Referenzmodell E3 (3 Seeds) trainieren, Hyperparameter grob prüfen (lr, Epochen) |
| KW 45 | 2.–8.11. | Experimente E0–E2 (Architektur, Transfer Learning) |
| KW 46 | 9.–15.11. | Experimente E4–E7 (Augmentation, Klassengewichte, Auflösung) |
| KW 47 | 16.–22.11. | Optional E8; Resultattabelle + Plots; erste Interpretation |
| KW 48 | 23.–29.11. | Grad-CAM-Analyse, Fehleranalyse |
| KW 49 | 30.11.–6.12. | Notebook-Texte, Diskussion, Limitationen schreiben |
| KW 50 | 7.–13.12. | Review in der Gruppe, finaler Durchlauf mit allen Outputs |
| KW 51 | 14.–18.12. | **Abgabe Fr 18.12., 12:00** (Repo öffentlich, Link hochladen) |

## 5. Zusammenarbeit

- **Ein Notebook, ein Split:** Alle arbeiten mit `notebooks/BUSI_Deep_Learning.ipynb` und `splits/busi_split.csv`.
- **Experimente aufteilen:** Im Notebook `RUN_ONLY = {"E4_noaug", ...}` setzen, damit jede Person nur ihre Experimente trainiert.
- **Resultate zusammenführen:** Einen Google-Drive-Ordner `busi-deep-learning` in der Gruppe teilen und als Verknüpfung in „Meine Ablage“ ablegen. Alle `runs/*/metrics.json` landen dort, und Abschnitt 6.1 liest automatisch alle Resultate ein.
- **Git:** Kleine Commits, Notebook vor dem Commit nur mit relevanten Outputs. Grosse Dateien (Checkpoints, Bilder) nie committen.

## 6. Struktur der Abgabe (Notebook)

1. Einleitung & Fragestellung
2. Daten & EDA (inkl. Duplikat-Befund)
3. Methodik (Split, Modelle, Training, Metriken)
4. Resultate der Experimente (Tabelle, Balkendiagramm mit Seed-Streuung, Lernkurven)
5. Erklärbarkeit (Grad-CAM, Masken-Overlap, Fehleranalyse)
6. Diskussion & Limitationen
7. Fazit

## 7. Risiken & Gegenmassnahmen

| Risiko | Gegenmassnahme |
|--------|----------------|
| Colab-Verbindungsabbruch / GPU-Limit | Checkpoints auf Drive, Resume-Logik, Experimente auf mehrere Accounts verteilen |
| Unterschiede durch Zufall statt Faktor | 3 Seeds, fixer Split, Streuung berichten |
| Data Leakage durch Duplikate | Gruppierter Split per Perceptual Hash |
| Label-Rauschen (widersprüchliche Duplikate) | Im Bericht thematisieren; optional Experiment ohne diese Gruppen |
| Shortcut Learning (Beschriftungen im Bild) | Grad-CAM prüfen; optional Ränder croppen |
| Kleiner Testsatz (112 Bilder) | Nur Unterschiede deutlich über der Seed-Streuung interpretieren |

## 8. Optionale Erweiterungen (falls Zeit bleibt)

- 5-fold Cross-Validation statt fixem Split für die zwei wichtigsten Varianten
- Segmentierung mit U-Net auf den Masken
- Test-Time Augmentation, Label Smoothing
- Kalibrierung (Reliability Diagram)

## Quellen

- Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). *Dataset of breast ultrasound images.* Data in Brief, 28, 104863. https://doi.org/10.1016/j.dib.2019.104863
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.

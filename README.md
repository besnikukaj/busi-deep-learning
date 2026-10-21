# BUSI – Brustultraschall-Klassifikation mit Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/besnikukaj/busi-deep-learning/blob/main/notebooks/BUSI_Deep_Learning.ipynb)

Gruppenprojekt im Modul **Deep Learning** (BSc Business AI, FHNW, HS 2026).
Wir klassifizieren Ultraschallbilder der Brust aus dem **BUSI-Datensatz** in *normal / benign / malignant*:
mit einem eigenen CNN (**BUSINet**) und mit **ResNet-18** (Transfer Learning). Dazu gehören ein Duplikat-Audit,
ein gruppierter Split mit 5-facher Kreuzvalidierung, Parameterstudien, eine Fehleranalyse und Grad-CAM,
das wir mit den Läsionsmasken messbar machen.

➡️ Plan, Experimente und Zeitplan: [`docs/PROJEKTPLAN.md`](docs/PROJEKTPLAN.md)

## Inhalt

| Datei | Zweck |
|---|---|
| `notebooks/BUSI_Deep_Learning.ipynb` | Hauptnotebook = Abgabe. Kapitel 1–11 folgen dem Bewertungsraster, Kapitel 12 ist das Experimentierjournal |
| `splits/busi_split.csv` | Fixer Split für alle: Testset, 5 CV-Folds, naiver Split (Leakage-Demo), entfernte Konfliktbilder |
| `docs/PROJEKTPLAN.md` | Fragestellung, Experimente, Zeitplan, Aufgabenteilung |
| `requirements.txt` | nur nötig, wenn ihr lokal statt in Colab arbeitet |

## Schnellstart (Google Colab)

1. Notebook über den Badge oben öffnen.
2. *Laufzeit → Laufzeittyp ändern → T4 GPU*.
3. Erst mit `QUICK_RUN = True` durchlaufen lassen (wenige Minuten), dann mit `False` für echte Resultate.
   Quick-Runs landen in einem eigenen Ordner (`runs_quick/`) und stören die echten Resultate nicht.
4. Daten werden automatisch geladen. Resultate und Checkpoints landen auf Google Drive unter `MyDrive/busi-deep-learning/`.
   Bricht Colab ab: einfach erneut ausführen. Fertige Folds werden übersprungen, angefangene setzen bei der letzten Epoche fort.

## Arbeiten im Team

- **Experimente aufteilen:** In Kapitel 9 `RUN_NOW = ["E5_lr_1e-3", ...]` setzen und `RUN_BY` mit eurem Namen füllen.
- **Ein gemeinsamer Drive-Ordner:** Den Ordner `busi-deep-learning` in Drive teilen und bei allen als Verknüpfung in
  «Meine Ablage» ablegen. Dann liest das Notebook alle Resultate gemeinsam ein (Tabelle, Plots, Log in Kapitel 12).
- **Notebook speichern:** *Datei → Kopie in GitHub speichern* → `besnikukaj/busi-deep-learning`, Branch `main`.
  Notebooks lassen sich nicht sauber mergen: **eine Person pro Notebook gleichzeitig**, kurz im Gruppenchat absprechen.
- Bilder, Checkpoints (`.pt`) und Outputs nie committen; `.gitignore` verhindert das.

## Experimente

Referenz **E3**: ResNet-18 vortrainiert + Finetuning (LR 1e-4), Augmentation «standard», gewichteter Loss, 224 px.
Pro Experiment wird genau ein Faktor geändert; alle Werte sind Mittelwert ± Std über 5 Folds.

| ID | Faktor | Variante |
|---|---|---|
| E1 | Eigenes Modell | BUSINet (VGG-artig, 1 Kanal, von Grund auf) |
| E2 | Transfer Learning | ResNet-18, Backbone eingefroren |
| **E3** | **Referenz** | ResNet-18, Finetuning |
| E4 | Datensplit | naiver Split ohne Duplikatgruppen (Leakage-Demo) |
| E5 / E6 | Lernrate | 1e-3 / 1e-5 |
| E7 / E8 | Batchgrösse | 16 / 64 |
| E9 / E10 | Augmentation | keine / stark |
| E11 | Klassenungleichgewicht | ohne Klassengewichte |
| E12 / E13 | Netzwerkgrösse | BUSINet schmal (16) / breit (64) |
| E14 | Auflösung | 128 px |
| E15 | Vortraining | ResNet-18 ohne ImageNet-Gewichte |
| E16 | Architektur | EfficientNet-B0 |

Das finale Modell (Ensemble der 5 Fold-Modelle) wird **einmal** auf dem Testset (153 Bilder) ausgewertet.

## Daten

**BUSI** (Al-Dhabyani et al., 2020): 780 PNG-Bilder von 600 Patientinnen, 3 Klassen, mit Läsionsmasken.
Das Notebook lädt die Bilder aus [JissaAanJuby/Breast-Cancer-Multimodal-Analysis](https://github.com/JissaAanJuby/Breast-Cancer-Multimodal-Analysis)
(Kopie von [Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)), Fallback `kagglehub`.
Die Bilder kommen **nicht** ins Repo.

Wichtig: BUSI enthält Duplikate, teils mit widersprüchlichem Label (Pawłowska et al., 2023). Kapitel 2 findet sie per
Perceptual Hash, entfernt **18 Bilder in 8 Konfliktgruppen** und splittet so, dass Duplikate nie gleichzeitig
im Training und in der Validierung bzw. im Test landen.

## Termine

| Datum | Was |
|---|---|
| 21.10.2026 | Peer-Feedback Projektmethoden → Kapitel 1–6 sollten stehen |
| 04.11.2026 | Blockwoche → Zeit für die Experimente (Kapitel 8–9) |
| 18.12.2026, 12:00 | **Abgabe**: ausgeführtes Notebook inkl. Outputs bzw. öffentlicher Repo-Link |

## Team

Sarah Hakimi · Ivan Seidel · Besnik Ukaj · Kevin Ngo

## Quellen

- Al-Dhabyani, W., Gomaa, M., Khaled, H. & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863.
- Pawłowska, A. et al. (2023). Letter to the Editor. Re: «Dataset of breast ultrasound images». *Data in Brief*, 48, 109247.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Tan, M. & Le, Q. (2019). EfficientNet. *ICML*.
- Selvaraju, R. R. et al. (2017). Grad-CAM. *ICCV*.
- Kursunterlagen und Kurs-Notebooks: [ysuter/FHNW-BAI-DeepLearning](https://github.com/ysuter/FHNW-BAI-DeepLearning)

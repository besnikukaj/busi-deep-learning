# BUSI – Brustultraschall-Klassifikation mit CNNs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/besnikukaj/busi-deep-learning/blob/main/notebooks/BUSI_Deep_Learning.ipynb)

Projekt im Modul **Deep Learning** (FHNW, HS 2026). Wir klassifizieren Ultraschallbilder aus dem
**BUSI-Datensatz** (780 Bilder, Klassen *normal / benign / malignant*) und untersuchen, **wie einzelne Faktoren**
(Transfer Learning, Architektur, Data Augmentation, Klassengewichte, Auflösung) die Leistung beeinflussen.
Mit **Grad-CAM** prüfen wir, ob das Modell tatsächlich auf die Läsion schaut. Die Masken dienen dabei als Referenz.

➡️ Ausführlicher Plan, Experimente und Zeitplan: [`docs/PROJEKTPLAN.md`](docs/PROJEKTPLAN.md)

## Schnellstart (Google Colab)

1. Auf den Badge **Open in Colab** oben klicken.
2. *Laufzeit → Laufzeittyp ändern → T4 GPU*.
3. Für einen ersten Test `QUICK_RUN = True` setzen (dauert wenige Minuten), dann *Alle ausführen*.
4. Für die echten Experimente `QUICK_RUN = False`. Mit `RUN_ONLY = {...}` lassen sich die Experimente in der Gruppe aufteilen.

Die Bilder werden automatisch heruntergeladen. Checkpoints und Resultate landen in Google Drive unter
`MyDrive/busi-deep-learning/`. Bricht die Verbindung ab, setzt das Notebook beim nächsten Ausführen fort.

## Lokal ausführen

```bash
pip install -r requirements.txt
jupyter lab notebooks/BUSI_Deep_Learning.ipynb
```

Lokal werden die Daten nach `data/` und Resultate nach `outputs/` geschrieben (beides nicht versioniert).

## Struktur

```
├── notebooks/BUSI_Deep_Learning.ipynb   # Haupt-Notebook (Colab-ready)
├── splits/busi_split.csv                # fixer, gruppierter Train/Val/Test-Split (für alle gleich)
├── docs/PROJEKTPLAN.md                  # Fragestellung, Experimente, Zeitplan, Aufgaben
└── requirements.txt
```

## Experimente

| ID | Faktor | Variante |
|----|--------|----------|
| E0 | Architektur | kleines CNN von Grund auf |
| E1 | Transfer Learning | ResNet18 ohne Vortraining |
| E2 | Transfer Learning | ResNet18, Backbone eingefroren |
| **E3** | **Referenz** | ResNet18 vortrainiert + fine-tuned, leichte Augmentation, Klassengewichte, 224 px |
| E4 / E5 | Augmentation | keine / stark |
| E6 | Klassenungleichgewicht | ohne Klassengewichte |
| E7 | Auflösung | 128 px |
| E8 | Architektur | EfficientNet-B0 (optional) |

Jede Variante wird mit 3 Seeds trainiert und auf demselben Testset (112 Bilder) ausgewertet.

## Daten

BUSI: Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). *Dataset of breast ultrasound images.*
Data in Brief, 28, 104863. Bezug über [Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)
bzw. die Kopie in [JissaAanJuby/Breast-Cancer-Multimodal-Analysis](https://github.com/JissaAanJuby/Breast-Cancer-Multimodal-Analysis).
Die Bilder sind **nicht** Teil dieses Repos.

## Team

- Besnik Ukaj
- _weitere Gruppenmitglieder_

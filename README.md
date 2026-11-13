# BUSI – Brustultraschall-Klassifikation mit Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/besnikukaj/busi-deep-learning/blob/main/BUSI_Deep_Learning.ipynb)

Gruppenprojekt im Modul **Deep Learning** (BSc Business AI, FHNW, HS 2026).
Wir klassifizieren Ultraschallbilder der Brust (BUSI-Datensatz) in *normal / benign / malignant*,
mit einem eigenen CNN (BUSINet) und mit ResNet-18 (Transfer Learning).

**Team:** Sarah Hakimi · Ivan Seidel · Besnik Ukaj · **Abgabe:** 18.12.2026, 12:00

## Ausführen

1. Notebook über den Badge oben in Colab öffnen.
2. *Laufzeit → Laufzeittyp ändern → T4 GPU*.
3. Zuerst `QUICK_RUN = True` (wenige Minuten), dann `False` für echte Resultate.
4. Die Bilder werden automatisch geladen. Resultate landen auf Google Drive unter `MyDrive/busi-deep-learning/`.

## Experimente

Referenz ist **E3** (ResNet-18 mit Finetuning). Pro Experiment ändern wir genau einen Faktor.

| ID | Frage | Wer |
|---|---|---|
| E1 | Wie gut ist ein eigenes kleines Netz (BUSINet)? | Besnik |
| E2 | Reichen ImageNet-Merkmale ohne Anpassung (ResNet-18 eingefroren)? | Besnik |
| **E3** | **Referenz:** ResNet-18 Finetuning | Besnik |
| E4 / E5 | Lernrate 1e-3 / 1e-5 | Sarah |
| E6 | Batchgrösse 16 | Sarah |
| E7 | ohne Augmentation | Sarah |
| E8 | BUSINet schmaler (16 statt 32) | Ivan |
| E9 | ohne Klassengewichte | Ivan |
| E10 | naiver Split (Data Leakage) | Ivan |

Eigene Experimente in Kapitel 9 über `RUN_NOW` auswählen. E1–E3 rechnet eine Person, weil Kapitel 10–11 deren Modelle brauchen.

## Zusammenarbeit

- Den Drive-Ordner `busi-deep-learning` teilen, dann liest das Notebook alle Resultate gemeinsam.
- Speichern mit *Datei → Kopie in GitHub speichern* (Branch `main`). Immer nur eine Person gleichzeitig am Notebook.

## Quellen

- Al-Dhabyani, W. et al. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863.
- Pawłowska, A. et al. (2023). Letter to the Editor. Re: «Dataset of breast ultrasound images». *Data in Brief*, 48, 109247.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Selvaraju, R. R. et al. (2017). Grad-CAM. *ICCV*.
- Kursunterlagen: [ysuter/FHNW-BAI-DeepLearning](https://github.com/ysuter/FHNW-BAI-DeepLearning)

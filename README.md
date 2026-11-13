# BUSI – Brustultraschall-Klassifikation mit Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/besnikukaj/busi-deep-learning/blob/main/notebooks/BUSI_Deep_Learning.ipynb)

Gruppenprojekt im Modul **Deep Learning** (BSc Business AI, FHNW, HS 2026).
Wir klassifizieren Ultraschallbilder der Brust aus dem **BUSI-Datensatz** in *normal / benign / malignant*:
mit einem eigenen CNN (**BUSINet**) und mit **ResNet-18** (Transfer Learning). Dazu gehören ein Duplikat-Audit,
ein gruppierter Split mit 5-facher Kreuzvalidierung, Parameterstudien, eine Fehleranalyse und Grad-CAM,
das wir mit den Läsionsmasken messbar machen.

➡️ Plan, Experimente und Zeitplan: [`docs/PROJEKTPLAN.md`](docs/PROJEKTPLAN.md)
➡️ Können wir alles erklären? [`docs/VERSTAENDNIS_CHECK.md`](docs/VERSTAENDNIS_CHECK.md)

## Inhalt

| Datei | Zweck |
|---|---|
| `notebooks/BUSI_Deep_Learning.ipynb` | Hauptnotebook = Abgabe. Kapitel 1–11 folgen dem Bewertungsraster, Kapitel 12 ist das Experimentierjournal |
| `splits/busi_split.csv` | Split zum Nachschlagen (Testset, 5 Folds, naiver Split). Das Notebook berechnet ihn selbst und speichert ihn auf Drive |
| `docs/PROJEKTPLAN.md` | Fragestellung, Experimente, Zeitplan, Aufgabenteilung |
| `docs/VERSTAENDNIS_CHECK.md` | Fragen, die der Dozent stellen könnte, mit Musterantworten |
| `requirements.txt` | nur nötig, wenn ihr lokal statt in Colab arbeitet |

## Schnellstart (Google Colab)

1. Notebook über den Badge oben öffnen.
2. *Laufzeit → Laufzeittyp ändern → T4 GPU*.
3. Erst mit `QUICK_RUN = True` durchlaufen lassen (wenige Minuten), dann mit `False` für echte Resultate.
   Quick-Runs landen in einem eigenen Ordner (`results_quick/`) und stören die echten Resultate nicht.
4. Die Daten werden automatisch geladen. Resultate und Modelle landen auf Google Drive unter `MyDrive/busi-deep-learning/`.
   Bricht Colab ab: einfach erneut ausführen. Fertige Experimente werden übersprungen, ein angefangenes startet neu.

## Arbeiten im Team

- **Experimente aufteilen:** In Kapitel 9 `RUN_NOW = ["E4_lr_1e-3", ...]` auf die eigenen Experimente setzen.
  Die Hauptmodelle E1–E3 rechnet **eine** Person, weil Kapitel 10–11 deren gespeicherte Modelle brauchen.
- **Ein gemeinsamer Drive-Ordner:** Den Ordner `busi-deep-learning` in Drive teilen und bei allen als Verknüpfung in
  «Meine Ablage» ablegen. Dann liest das Notebook alle Resultate gemeinsam ein.
- **Notebook speichern:** *Datei → Kopie in GitHub speichern* → `besnikukaj/busi-deep-learning`, Branch `main`.
  Notebooks lassen sich nicht sauber mergen: **eine Person pro Notebook gleichzeitig**, kurz im Gruppenchat absprechen.
- Bilder, Modelle (`.pt`) und Outputs nie committen; `.gitignore` verhindert das.

## Experimente

Referenz **E3**: ResNet-18 vortrainiert + Finetuning (Backbone-LR 1e-4, Kopf-LR 1e-3 wie im Kurs-Notebook W06),
Batch 32, Augmentation, gewichteter Loss, 224 px. Pro Experiment wird genau ein Faktor geändert;
alle Werte sind Mittelwert ± Std über 5 Folds.

| ID | Frage | Variante |
|---|---|---|
| E1 | Wie gut ist ein eigenes kleines Netz? | BUSINet (VGG-artig, 1 Kanal, von Grund auf) |
| E2 | Reichen ImageNet-Merkmale ohne Anpassung? | ResNet-18, Backbone eingefroren |
| **E3** | **Referenz** | ResNet-18, Finetuning |
| E4 / E5 | Wie empfindlich ist Finetuning auf die Lernrate? | Backbone-LR 1e-3 / 1e-5 |
| E6 | Hilft eine kleinere Batchgrösse? | Batch 16 |
| E7 | Brauchen wir Augmentation? | ohne Augmentation |
| E8 | Ist BUSINet zu gross? | BUSINet halb so breit (16 statt 32), Vergleich mit E1 |
| E9 | Helfen Klassengewichte der Sensitivität malignant? | ohne Klassengewichte |
| E10 | Wie stark täuscht Data Leakage? | naiver Split ohne Duplikatgruppen |

Das finale Modell (Ensemble der 5 Fold-Modelle) wird **einmal** auf dem Testset ausgewertet.

## Daten

**BUSI** (Al-Dhabyani et al., 2020): 780 PNG-Bilder von 600 Patientinnen, 3 Klassen, mit Läsionsmasken.
Das Notebook lädt die Bilder aus [JissaAanJuby/Breast-Cancer-Multimodal-Analysis](https://github.com/JissaAanJuby/Breast-Cancer-Multimodal-Analysis)
(Kopie von [Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)).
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

Sarah Hakimi · Ivan Seidel · Besnik Ukaj

## Quellen

- Al-Dhabyani, W., Gomaa, M., Khaled, H. & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863.
- Pawłowska, A. et al. (2023). Letter to the Editor. Re: «Dataset of breast ultrasound images». *Data in Brief*, 48, 109247.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Selvaraju, R. R. et al. (2017). Grad-CAM. *ICCV*.
- Kokhlikyan, N. et al. (2020). Captum: A unified and generic model interpretability library for PyTorch. *arXiv:2009.07896*.
- Kursunterlagen und Kurs-Notebooks: [ysuter/FHNW-BAI-DeepLearning](https://github.com/ysuter/FHNW-BAI-DeepLearning)

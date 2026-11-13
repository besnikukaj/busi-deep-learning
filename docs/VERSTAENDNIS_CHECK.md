# Verständnis-Check – Fragen, die der Dozent stellen könnte

So benutzen: Eine Person liest die Frage vor, die anderen antworten **ohne** nachzuschauen. Erst dann die Musterantwort lesen.
Wer eine Frage nicht in 2–3 Sätzen beantworten kann, schaut sich die angegebene Stelle im Notebook nochmals an.

## Daten & Split

**1. Warum macht ihr die Bilder mit einem schwarzen Rand quadratisch, statt sie einfach auf 224 × 224 zu ziehen?** *(Kap. 0.1)*
> Die Bilder haben sehr unterschiedliche Seitenverhältnisse. Beim Ziehen würde die Läsion verzerrt, obwohl ihre Form («höher als breit») ein Hinweis auf Bösartigkeit ist. Der Rand enthält keine Information und verändert die Form nicht.

**2. Was ist ein Perceptual Hash, und wozu braucht ihr ihn?** *(Kap. 2.1)*
> Ein 64-Bit-Fingerabdruck des Bildinhalts: Ähnliche Bilder haben fast gleiche Bits. Wir zählen die unterschiedlichen Bits (Hamming-Distanz) und finden so Kopien, auch wenn sie leicht verändert sind. Damit verhindern wir, dass dieselbe Aufnahme im Training und in der Validierung landet.

**3. Was wäre passiert, wenn ihr die Duplikate ignoriert hättet?** *(Kap. 2, Experiment E10)*
> Data Leakage: Das Netz sieht ein Bild im Training und wird dann an einer Kopie davon «geprüft». Es kann sie auswendig lernen, und die Validierungswerte sind zu gut. E10 misst genau diesen Effekt mit einem naiven Split.

**4. Warum habt ihr 18 Bilder ganz entfernt?** *(Kap. 2.2)*
> Es sind 8 Gruppen, in denen dieselbe Aufnahme unterschiedliche Labels hat (z.B. benign und malignant). Wir können nicht entscheiden, welches Label stimmt, und ein Bild mit zwei Labels verwirrt Training und Evaluation. Das passt zum publizierten Audit von Pawłowska et al. (2023).

**5. Was bedeutet «stratifiziert» und «gruppiert» bei `StratifiedGroupKFold`?** *(Kap. 2.3)*
> Stratifiziert: In jedem Fold ist die Klassenverteilung ungefähr gleich wie im ganzen Datensatz. Gruppiert: Alle Bilder einer Duplikatgruppe landen im selben Fold. Beides gleichzeitig verhindert zufällige Verzerrungen und Leakage.

**6. Warum Kreuzvalidierung statt eines einfachen Train/Val/Test-Splits?** *(Kap. 2.3)*
> Mit rund 600 Bildern hätte ein einzelnes Validierungsset nur etwa 30 maligne Bilder, ein Fehler mehr verschiebt die Sensitivität um über 3 Prozentpunkte. Mit 5 Folds bekommen wir einen Mittelwert und eine Streuung und sehen, ob ein Unterschied zwischen Experimenten echt oder Zufall ist.

**7. Wofür ist das Testset, und warum nur einmal?** *(Kap. 10.1)*
> Es ist die ehrliche Schätzung, wie gut das Modell auf neuen Daten ist. Würden wir es mehrmals anschauen und danach das Modell anpassen, hätten wir indirekt auf dem Testset optimiert, und die Zahl wäre zu optimistisch.

## Metriken & Loss

**8. Warum ist Accuracy hier keine gute Metrik?** *(Kap. 3)*
> 56 % der Bilder sind benign. Ein Modell, das immer «benign» sagt, hätte schon über 50 % Accuracy, fände aber keinen einzigen Krebs. Balanced Accuracy mittelt die Trefferquote pro Klasse und ist dagegen robust.

**9. Warum ist die Sensitivität für malignant eure Hauptmetrik?** *(Kap. 3)*
> Ein übersehener Krebs (falsch negativ) ist der teuerste Fehler, ein Fehlalarm führt «nur» zu einer zusätzlichen Abklärung. Darum schauen wir zuerst, wie viele maligne Fälle gefunden werden, und mit der Spezifität, wie viele Fehlalarme es dafür gibt.

**10. Wie funktionieren die Klassengewichte im Loss?** *(Kap. 5, Experiment E9)*
> Jede Klasse bekommt das Gewicht *Anzahl Bilder / (3 × Bilder dieser Klasse)*. Seltene Klassen (normal, malignant) zählen dadurch mehr, die häufige Klasse benign weniger. So optimiert das Netz nicht nur für benign. Ob das die Sensitivität verbessert, prüft E9.

**11. Warum gibt es im Modell keine Softmax-Schicht?** *(Kap. 5)*
> `nn.CrossEntropyLoss` erwartet die Rohwerte (Logits) und rechnet die Softmax selbst. Eine zusätzliche Softmax im Modell wäre doppelt und würde das Lernen stören (Folien Woche 4, «Typische Fehler»). Für die Wahrscheinlichkeiten wenden wir die Softmax erst bei der Auswertung an.

## Modelle & Training

**12. Was ist der Unterschied zwischen eingefrorenem ResNet (E2) und Finetuning (E3)?** *(Kap. 6)*
> Eingefroren: Die vortrainierten Gewichte bleiben fix, nur der neue Kopf mit 3 Ausgängen lernt. Finetuning: Alle Gewichte lernen, das Backbone mit kleiner Lernrate (1e-4), der neue Kopf mit 1e-3. Finetuning kann sich an Ultraschall anpassen, braucht aber mehr Daten und Rechenzeit.

**13. Warum schaltet ihr BatchNorm beim eingefrorenen Modell in den eval-Modus?** *(Kap. 8.1)*
> `requires_grad = False` stoppt nur die Gradienten. BatchNorm passt im Trainingsmodus trotzdem seine gespeicherten Mittelwerte und Varianzen an die neuen Bilder an, dann wäre das Backbone nicht mehr wirklich eingefroren. Diesen Stolperstein zeigt das Kurs-Notebook W06.

**14. Wie ist euer eigenes Netz BUSINet aufgebaut, und warum so?** *(Kap. 7)*
> 4 Blöcke aus je 2 Faltungen (3×3) mit BatchNorm und ReLU, danach MaxPooling, wie bei VGG. Die Bildgrösse halbiert sich pro Block, die Kanäle verdoppeln sich. Am Schluss Global Average Pooling, Dropout und eine lineare Schicht. GAP und Dropout halten die Parameterzahl klein und wirken gegen Overfitting, was bei 600 Bildern wichtig ist.

**15. Was macht Early Stopping, und welches Modell verwendet ihr am Ende eines Folds?** *(Kap. 8.1)*
> Wir brechen ab, wenn der Validierungs-Loss 8 Epochen lang nicht besser wird, höchstens nach 40 Epochen. Verwendet wird nicht das letzte Modell, sondern das mit dem tiefsten Validierungs-Loss. So bestimmt die Validierung die Trainingsdauer und wir vermeiden Overfitting.

**16. Warum verändert jedes Experiment nur einen Parameter?** *(Kap. 9)*
> Nur so können wir einen Unterschied einem bestimmten Faktor zuschreiben. Ändern wir zwei Dinge gleichzeitig, wissen wir nicht, welches den Effekt verursacht hat. Genau das ist die Schwäche des Vergleichs E1 vs. E3 (Architektur **und** Vortraining unterschiedlich).

**17. Ab wann ist ein Unterschied zwischen zwei Experimenten «echt»?** *(Kap. 9)*
> Wenn der Abstand der Mittelwerte deutlich grösser ist als die Streuung (± Std) über die Folds. Liegen die Bereiche übereinander, kann der Unterschied auch Zufall sein, und wir behaupten keinen Effekt. Ein formaler Test wäre genauer, liegt aber ausserhalb unseres Projekts.

## Auswertung & Erklärbarkeit

**18. Was ist das Ensemble in Kapitel 10?** *(Kap. 10.1)*
> Wir haben pro Fold ein Modell, also 5 Modelle. Für das Testset mitteln wir ihre Wahrscheinlichkeiten und nehmen die Klasse mit dem höchsten Mittelwert. Das ist stabiler als ein einzelnes Modell und braucht kein zusätzliches Training.

**19. Wie funktioniert Grad-CAM, und wie prüft ihr damit, ob das Netz «richtig hinschaut»?** *(Kap. 11)*
> Grad-CAM gewichtet die Feature Maps der letzten Faltungsschicht mit dem Gradienten der vorhergesagten Klasse und ergibt eine grobe Heatmap. Mit den Läsionsmasken messen wir, welcher Anteil der Heatmap in der Läsion liegt, und vergleichen ihn mit der Fläche der Läsion. Ist der Anteil viel grösser als die Fläche, schaut das Netz überdurchschnittlich auf die Läsion.

**20. Was kann Grad-CAM nicht beweisen?** *(Kap. 11)*
> Es zeigt, wo die Entscheidung «gestützt» wird, aber nicht, warum. Die Auflösung ist grob (7×7 Felder bei ResNet-18). Eine Heatmap auf der Läsion heisst nicht, dass das Netz medizinisch sinnvolle Merkmale nutzt, und eine Heatmap daneben kann auf Abkürzungen wie Text oder Messkreuze hinweisen.

# Vertebral Column Check

A screening aid for clinicians and radiographers. Enter five spine and pelvis measurements
taken from a patient's lateral X-ray, and get a screening result: normal, possible herniated
disc, or possible spondylolisthesis. It is a small Flask app on top
of a scikit-learn model trained on the UCI "Vertebral Column" data (310 patients).

**Headline:** the app is built to avoid telling a sick patient "Normal". With the most-likely-class
rule, the model missed **9.9%** of patients who had a condition. The app says "Normal" only when
P(Normal) is at least 64%, and that halves the misses to **5.5%**. The price is more unneeded
follow-ups: **32.0%** of normal patients are flagged, up from 23.2%. All figures are from
nested cross-validation (`analysis/results.json`).

> Educational project, not a medical device. One dataset from one orthopaedic centre, no
> clinical validation. A result is not a diagnosis.

![result page](./images/app_result.png)

<sub>Patient 2 in the data has a herniated disc. "Normal" is the model's single most likely class
(49%), so the most-likely-class rule would have missed it. The 64% rule sends the patient to a
check.</sub>

## Which mistake matters more

A screening tool can be wrong in two directions:

| Mistake | Consequence |
|---|---|
| A sick patient is told "Normal" | Treatment is delayed. **This is the expensive error.** |
| A normal patient is told "possible condition" | One extra follow-up check, which then clears them |
| Herniated disc and spondylolisthesis are swapped | The patient still goes to a follow-up, where the doctor finds the real condition |

So the app does not just take the most likely class:

1. It says **"Normal" only if P(Normal) ≥ 0.638**.
2. Otherwise it names the more likely of the two conditions and recommends a follow-up.

The threshold was chosen on training data only: it is the lowest value that still catches at
least 95% of the sick patients there. The target (95%) and the selection rule were fixed before
any model was evaluated.

## Results

Nested cross-validation: stratified 5-fold, repeated 10 times (50 test folds). Hyperparameters
and the threshold are tuned inside each training fold, so no test fold influences its own
model. Figures are means over the 50 folds.

| Model | Macro F1 | Missed (most likely class) | False alarms (most likely class) | **Missed (with threshold)** | **False alarms (with threshold)** |
|---|---|---|---|---|---|
| Logistic regression | **0.818** | 10.1% | **20.0%** | 4.6% | 35.4% |
| Gaussian naive Bayes | 0.790 | 9.6% | 27.9% | 5.0% | 40.4% |
| k-nearest neighbours | 0.753 | 15.7% | 25.7% | 4.7% | 49.2% |
| **SVM (chosen)** | 0.809 | 9.9% | 23.2% | 5.5% | **32.0%** |
| Decision tree | 0.767 | 11.6% | 30.5% | 3.5% | 63.9% |
| Random forest | 0.798 | 11.6% | 22.5% | 4.4% | 39.9% |
| Majority class (baseline) | 0.217 | 0% | 100% | – | – |

- **Missed** = share of sick patients (herniated disc or spondylolisthesis) told "Normal".
  **False alarms** = share of normal patients flagged for a follow-up.
- **Selection rule:** fewest false alarms at the 95% target. Ties within one standard error
  go to the simpler model. The SVM had the fewest false alarms (32.0%). Logistic regression
  (35.4%) was outside one standard error (1.3 points), so the SVM was chosen.
- **The target is not fully met on unseen patients.** It was set to 95% on the training folds;
  on the test folds the SVM caught 94.5%. The fold-to-fold spread is wide: the missed rate has
  a standard deviation of 3.9 points, and the false-alarm rate 9.3 points.
- **Herniated disc is the hard class.** With the threshold, 13.2% of herniated-disc patients
  are still told "Normal" (25.2% without it). For spondylolisthesis it is 2.5%. A herniated disc
  changes the measurements far less than a slipped vertebra.

**The chosen model with the threshold:** macro F1 0.815, accuracy 84.8%. Recall is 84.5% for
herniated disc, 68.0% for normal and 96.2% for spondylolisthesis. The final model is retrained
on all 310 patients: a linear-kernel SVM with C = 10, wrapped in a scaler pipeline
(`model/pipeline.joblib`, details in `model/metadata.json`).

**Checks on the chosen model:**

| Variant | Macro F1 | Missed | False alarms |
|---|---|---|---|
| 5 features (used) | 0.815 | 5.5% | 32.0% |
| 6 features, pelvic incidence added back | 0.814 | 5.5% | 32.3% |
| Outlier dropped (309 patients, as in 2020) | 0.814 | 5.7% | 31.2% |

Pelvic incidence equals pelvic tilt + sacral slope in every row (max difference 1e-8), so it
adds nothing. The app computes it rather than asking for it, so an impossible combination can't
be entered. Keeping the one extreme patient (spondylolisthesis grade 418) changes nothing.

## What changed from the 2020 version

The 2020 version picked an SVM because it scored **88.71%** test accuracy. That number came
from one 80/20 split (62 test patients, 11 of them with a herniated disc). `analysis/evaluate.py`
reproduces it exactly, then repeats the same model on 100 other random splits:

| Same model, same protocol | Accuracy | Herniated-disc recall |
|---|---|---|
| The 2020 split (seed 21) | 88.7% | 63.6% (7 of 11) |
| 100 other splits, mean | 86.0% | 69.1% |
| 100 other splits, range | 79.0% – 95.2% | 25% – 100% |

Only 29 of the 100 splits reach 88.7%. With 62 test patients, a single split cannot rank models
that differ by a few points.

Other fixes:

| 2020 | Now |
|---|---|
| Scaler fitted on all rows before the split (test data leaked into scaling) | Scaler inside a pipeline, fitted on training folds only |
| Hyperparameters tuned with the test split in view | Tuned inside each training fold (nested CV) |
| "Accuracy per class" = (TP + TN) / n, e.g. **90.3%** for herniated disc | Recall per class: **63.6%** on the same split, because the TN term counts other classes' correct answers |
| Most likely class always wins | "Normal" needs P(Normal) ≥ 0.638 (missed disease 9.9% → 5.5%) |
| Model selected on accuracy | Selected on missed disease and false alarms, with a rule fixed in advance |
| Pickled model from scikit-learn 0.22, loaded only under `__main__` | Pipeline saved with scikit-learn 1.6.1, version in `metadata.json`, loaded at startup |
| MySQL with the password written in the code | PostgreSQL, connection string from `.env`; the app runs without a database |
| Six inputs, unchecked | Five inputs, numbers validated, warning outside the training range |
| Pie chart via matplotlib | Probability bars in HTML, no plotting library |
| Images hot-linked from other websites | Images served from the repo |

The 2020 notebooks and artifacts are kept in [`legacy_2020/`](./legacy_2020/).

## The app

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app_ortho.py            # http://127.0.0.1:2070
```

Optional history log in PostgreSQL:

```bash
createdb history_vertebrae
psql -d history_vertebrae -f schema.sql
cp .env.example .env           # set DATABASE_URL=postgresql://<user>:<password>@localhost:5432/history_vertebrae
```

- **Without `.env`:** the app predicts and stores nothing.
- **With `.env`:** each check is stored with its measurements, the app's answer and the three
  probabilities.
- **The user is a clinician, not the patient:** the angles come from an X-ray reading.
  The patient fields (name or ID, age, height, weight, job) are optional, and the model does
  not use them.
- **Tested on PostgreSQL 15:** a full insert with and without profile fields, plus the
  no-database and server-down paths. In every case the prediction is still shown.

| Form | Result |
|---|---|
| ![form](./images/app_form.png) | ![result](./images/app_result.png) |

## Reproduce

```bash
python analysis/evaluate.py          # ~4 minutes; writes analysis/results.json
python analysis/evaluate.py --save   # also refits and saves model/pipeline.joblib + metadata.json
```

## Data

UCI Machine Learning Repository, [Vertebral Column](https://archive.ics.uci.edu/dataset/212/vertebral+column)
(`column_3C_weka.csv`). The data was built by Dr. Henrique da Mota at the Centre
Médico-Chirurgical de Réadaptation des Massues, Lyon. It has 310 patients: 150
spondylolisthesis, 100 normal, 60 herniated disc.

| Feature | Meaning |
|---|---|
| Pelvic tilt (°) | Angle between the vertical and the line from the femoral head to the middle of the sacral plate |
| Sacral slope (°) | Angle between the sacral plate and the horizontal |
| Pelvic incidence (°) | Pelvic tilt + sacral slope |
| Lumbar lordosis angle (°) | Curve of the lower spine, between T12 and the sacral plate |
| Pelvic radius (mm) | Distance from the hip axis to the back corner of the sacral plate |
| Grade of spondylolisthesis | How far one vertebra has slipped over the next |

## Limitations

- **Small and narrow data:** 310 patients from one centre. Measurement protocols and
  populations differ elsewhere.
- **Few herniated-disc patients:** 60 in total. Herniated disc is still the most-missed
  condition: 13.2% are told "Normal", even with the threshold.
- **The 95% target is a choice.** A higher target means more false alarms. The trade-off is
  shown above for each model.
- **Unstable tuning:** the most common hyperparameters across the 50 outer folds were chosen
  in only 20% of them, and the final model (linear, C = 10) is not that most common choice. The
  reported performance is for the whole procedure (tune, then threshold), not for one fixed
  configuration.
- **Probabilities:** they come from the SVM's built-in Platt scaling. They were not checked
  for calibration beyond log loss (0.342).

## Project structure

```
app_ortho.py            Flask app: form → prediction with the safety threshold → optional PostgreSQL log
analysis/evaluate.py    nested CV of 6 models, threshold tuning, selection, 2020 reproduction
analysis/results.json   all numbers in this README
model/                  pipeline.joblib (scaler + SVM) and metadata.json (threshold, ranges, CV estimate)
templates/              base, home, form, result pages; templates/image/ holds the pictures
schema.sql              PostgreSQL history table
legacy_2020/            original notebooks, pickles and profiling reports
```

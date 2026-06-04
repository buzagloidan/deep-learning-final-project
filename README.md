# זיהוי רגשות מתמונות פנים - FER-2013

פרויקט מסכם בקורס סדנה בלמידה עמוקה.

קישור לפרויקט:
https://github.com/buzagloidan/deep-learning-final-project

## קבצים מרכזיים

- `דוח-פרויקט-מסכם.pdf` - דוח הפרויקט הסופי.
- `notebooks/fer2013_emotion_recognition.ipynb` - מחברת להרצת הפרויקט.
- `src/fer_project/` - קוד המקור של המודל, טעינת הנתונים, האימון וההערכה.
- `scripts/` - סקריפטים להורדת/ייבוא הנתונים, יצירת split וסיכום הנתונים.
- `results/` - תוצרי ההערכה שעליהם מבוסס הדוח.
- `models/best_model.keras` - המודל הטוב ביותר שנשמר לפי ביצועי validation.
- `reports/figures/` - גרפי האימון ומטריצת הבלבול.
- `requirements.txt` - ספריות Python נדרשות.

## נתונים

מקור הנתונים:
https://www.kaggle.com/datasets/msambare/fer2013

הנתונים אינם כלולים בחבילת ההגשה בגלל גודל הקבצים. לאחר הורדה מ-Kaggle, יש למקם או לייבא אותם למבנה הבא:

```text
data/raw/fer2013/
├── train/
└── test/
```

אם הנתונים נשמרו כקובץ `archive.zip`, ניתן לייבא אותם כך:

```bash
python scripts/import_dataset.py /path/to/archive.zip
python scripts/create_validation_split.py --overwrite
```

## התקנה והרצה

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

אימון:

```bash
PYTHONPATH=src python -m fer_project.train --data-root data/processed/fer2013_split --epochs 15 --no-augmentation
```

הערכה:

```bash
PYTHONPATH=src python -m fer_project.evaluate --data-root data/processed/fer2013_split --model-path models/best_model.keras --output-dir results
```

## תוצאות סופיות

- Accuracy: `0.6453`
- Macro Precision: `0.6523`
- Macro Recall: `0.6165`
- Macro F1: `0.6305`

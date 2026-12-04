import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

DATASET = "dataset"
X, y = [], []
labels = sorted([d for d in os.listdir(DATASET) if os.path.isdir(os.path.join(DATASET, d))])

for label_id, label in enumerate(labels):
    folder = os.path.join(DATASET, label)
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        try:
            img = Image.open(path).convert("RGB").resize((64, 64))
            X.append(np.array(img).flatten() / 255.0)
            y.append(label_id)
        except Exception:
            pass

if len(X) < 4:
    print("Add at least 4 images inside dataset/healthy and dataset/diseased.")
    raise SystemExit

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Classes:", labels)
print("Accuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")

# использую для CreditScoringMLP
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from torch.utils.data import TensorDataset, DataLoader
from models.CreditScoringMLP.CreditScoringMLP import CreditScoringMLP

# использую для LogisticRegression и для RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from models.alg_ML.alg_ML import model_lg_regres, model_rand_tree
from rich import print



def load_and_prepare(csv_path: str, test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    y = df["SeriousDlqin2yrs"].astype(np.float32).values
    X = df.drop(columns=["SeriousDlqin2yrs"])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)

    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    return X_train, X_val, y_train, y_val, imputer, scaler

def train_model_alg(X_train, y_train, X_val, y_val):
    model_lg_regres.fit(X_train, y_train)
    y_pred = model_lg_regres.predict(X_val)
    y_pred_proba = model_lg_regres.predict_proba(X_val)[:, 1]

    print(f"Accuracy: {accuracy_score(y_val, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, y_pred_proba):.4f}")
    print("\nОтчет по классификации для логистической регрессии:")
    print(classification_report(y_val, y_pred))

    model_rand_tree.fit(X_train, y_train)
    y_pred = model_rand_tree.predict(X_val)
    y_pred_proba = model_rand_tree.predict_proba(X_val)[:, 1]

    print(f"Accuracy: {accuracy_score(y_val, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, y_pred_proba):.4f}")
    print("\nОтчет по классификации для случайного леса решений:")
    print(classification_report(y_val, y_pred))


def train_model(X_train, y_train, X_val, y_val,
                epochs=100, batch_size=1024, lr=1e-3, device="cpu"):
    device = torch.device(device)

    X_tr = torch.from_numpy(X_train)
    y_tr = torch.from_numpy(y_train)
    X_va = torch.from_numpy(X_val).to(device)
    y_va = torch.from_numpy(y_val).to(device)

    train_ds = TensorDataset(X_tr, y_tr)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = CreditScoringMLP(n_features=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    # pos_weight = #neg / #pos — аналог class_weight='balanced'
    pos = y_train.sum()
    neg = len(y_train) - pos
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc, best_state = 0.0, None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # защита от взрыва
            optimizer.step()

        # валидация
        model.eval()
        with torch.no_grad():
            val_logits = model(X_va)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        auc = roc_auc_score(y_val, val_probs)
        ap  = average_precision_score(y_val, val_probs)
        scheduler.step(auc)

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch+1:3d} | val ROC-AUC {auc:.4f} | val PR-AUC {ap:.4f}")

    model.load_state_dict(best_state)
    return model, best_auc

@torch.no_grad()
def predict_proba(model, X, device="cpu"):
    model.eval()
    model = model.to(device)
    logits = model(torch.from_numpy(X.astype(np.float32)).to(device))
    return torch.sigmoid(logits).cpu().numpy()



def training_all_models():
    X_train, X_val, y_train, y_val, _, _ = load_and_prepare("models/data/GiveMeSomeCredit/cs-training.csv")

    train_model_alg(X_train, y_train, X_val, y_val)
    
    model, best_auc = train_model(X_train, y_train, X_val, y_val)
    probs = predict_proba(model, X_val)
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y_val, probs)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_thr = thr[np.argmax(f1s)]
    preds = (probs >= best_thr).astype(int)

    print(f"\nBest val ROC-AUC: {best_auc:.4f}")
    print(f"Best threshold:   {best_thr:.4f}")
    print(f"F1 at best thr:   {f1_score(y_val, preds):.4f}")

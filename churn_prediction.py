import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


def generate_data(n_samples=2000, seed=42):
    np.random.seed(seed)
    tenure_months = np.random.randint(1, 73, n_samples)
    monthly_charges = np.round(np.random.uniform(20.0, 120.0, n_samples), 2)
    support_calls = np.random.poisson(1.8, n_samples)
    contract_type = np.random.choice([0, 1, 2], size=n_samples, p=[0.55, 0.25, 0.20])
    total_charges = np.round(tenure_months * monthly_charges + np.random.normal(0, 15, n_samples), 2)
    total_charges = np.maximum(total_charges, monthly_charges)

    churn_score = (
        0.03 * monthly_charges
        - 0.04 * tenure_months
        + 0.45 * support_calls
        - 0.90 * contract_type
        - 1.2
    )
    churn_prob = 1 / (1 + np.exp(-churn_score))
    churn = (np.random.rand(n_samples) < churn_prob).astype(int)

    return pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_calls": support_calls,
        "contract_type": contract_type,
        "churn": churn
    })


def main():
    try:
        df = pd.read_csv("churn_data.csv")
        print("Loaded existing churn_data.csv")
    except FileNotFoundError:
        df = generate_data()
        df.to_csv("churn_data.csv", index=False)
        print("Generated and saved churn_data.csv")

    print("Dataset shape:", df.shape)
    print(df.head())

    # Exploratory Data Analysis (EDA)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    sns.countplot(data=df, x="churn", palette="Set2")
    plt.title("Customer Churn Distribution (0 = Retained, 1 = Churned)")

    plt.subplot(1, 2, 2)
    sns.boxplot(data=df, x="churn", y="monthly_charges", palette="Set2")
    plt.title("Monthly Charges vs. Churn")

    plt.tight_layout()
    plt.savefig("churn_eda.png", dpi=150)
    plt.close()
    print("Saved EDA chart to churn_eda.png")

    # Train/Test Split & Model Training
    X = df.drop("churn", axis=1)
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {acc:.2%}\n")
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Save trained model
    joblib.dump(model, "churn_model.joblib")
    print("Saved trained model to churn_model.joblib")


if __name__ == "__main__":
    main()

'''
In this specific code context, deciding not to use train_test_split is completely correct and logical.

Usually, in machine learning, we split data into training and testing sets to check model accuracy, but your script's purpose and workflow are different. The main reasons for this are as follows:

It is an active-learning and retraining system (Online/Incremental Learning)
The primary job of this code is to continuously take new data from the user, immediately append it to a CSV file, and retrain the model on the entire updated dataset.

Reason: Here, your main goal is not to test the model, but to continuously expand the model's knowledge base with every new input and make it better in real time.

Maximized Data Utilization
In e-commerce or product categorization, initial data can be very scarce or limited to begin with.

Reason: If you use train_test_split here to reserve 20% or 30% of the data for testing, the model won't even be able to learn the patterns for those products. The more text variations Logistic Regression receives, the more accurate its predictions will be.
'''
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

CSV_FILE = Path("products.csv")

# Ask for a product category and validate the input.
def get_category():
    while True:
        category = input("Enter the correct category: ").strip()

        if category:
            return category

        print("Category cannot be empty.")


# Load existing products.
def load_products():
    df = pd.read_csv(CSV_FILE)

    required_columns = {"product_name", "description", "category"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain product_name, description, category."
        )

    df = df.dropna(subset=["product_name", "description", "category"])
    return df


# Train or retrain the model.
def train_model(df):
    # Combine product name and description into one text field.
    X = (
        df["product_name"].astype(str)
        + " "
        + df["description"].astype(str)
    )

    y = df["category"].astype(str).str.strip()

    if y.nunique() < 2:
        raise ValueError("At least two different categories are required.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X, y)
    return model


# Add a new product to the CSV and retrain.
def save_product(df, model, name, description, category):
    new_row = pd.DataFrame([{
        "product_name": name,
        "description": description,
        "category": category
    }])

    updated_df = pd.concat([df, new_row], ignore_index=True)
    updated_df.to_csv(CSV_FILE, index=False)

    # Train again using the updated CSV.
    new_model = train_model(updated_df)

    print(f"\nProduct saved with category: {category}")
    print("CSV updated and model retrained.")

    return updated_df, new_model


def main():
    df = load_products()
    #print(df['product_name'])
    model = train_model(df)

    print("Product Category Prediction System")
    print("Type 'exit' as the product name to stop.")

    while True:
        print("\n--- New Product ---")

        name = input("Product name: ").strip()

        if name.lower() == "exit":
            print("Goodbye!")
            break

        if not name:
            print("Product name cannot be empty.")
            continue

        description = input("Product description: ").strip()

        if not description:
            print("Description cannot be empty.")
            continue

        text = name + " " + description

        # Predict category and estimate model confidence.
        prediction = model.predict([text])[0]
        probabilities = model.predict_proba([text])[0]
        confidence = max(probabilities)

        print(f"\nPredicted category: {prediction}")
        print(f"Model confidence: {confidence:.1%}")

        if confidence < 0.45:
            print("This product may not match existing categories.")

        answer = input(
            "Is this category correct? (yes/no): "
        ).strip().lower()

        if answer in ("yes", "y"):
            category = prediction
        else:
            print("Please correct the category.")
            category = get_category()

        # Save every confirmed/corrected example and retrain.
        df, model = save_product(
            df, model, name, description, category
        )


if __name__ == "__main__":
    main()
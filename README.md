# Product Category ML

A small text-classification project that predicts product categories from a product name and description.

The project includes a command-line interface and a Streamlit web interface. Both use a scikit-learn pipeline with TF-IDF features and logistic regression. Confirmed or corrected predictions are saved to `products.csv`, and the CLI retrains the model immediately with the updated dataset.

## Features

- Predicts a product category from its name and description
- Reports the model's prediction confidence
- Supports confirmed and manually corrected category feedback
- Adds approved examples to `products.csv`
- Retrains the classifier after each CLI submission
- Provides both terminal and browser-based interfaces

## Project Files

- `app.py` - Interactive command-line classifier
- `web.py` - Streamlit web classifier
- `products.csv` - Training dataset and feedback storage
- `requirements.txt` - Python dependencies

The dataset must contain these columns:

```text
product_name,description,category
```

## Requirements

- Python 3.9 or newer
- pandas
- scikit-learn
- Streamlit

## Installation

Clone the repository and install the required packages:

```bash
git clone https://github.com/manojjoshi7/product_category_ml.git
cd product_category_ml
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas scikit-learn streamlit
```

On Windows, activate the virtual environment with:

```bash
.venv\Scripts\activate
```

## Run the CLI

From the repository root:

```bash
python app.py
```

Enter a product name and description. The model suggests a category and its confidence. Confirm the suggestion or enter a corrected category; the confirmed example is appended to `products.csv` and the model is retrained.

Type `exit` at the product name prompt to stop.

## Run the Web App

From the repository root:

```bash
streamlit run web.py
```

Open the local URL shown by Streamlit, enter a product name and description, and submit the form. You can confirm the suggestion or choose or add the correct category.

## How It Works

1. The product name and description are combined into one text input.
2. `TfidfVectorizer` converts the text into word and bigram features.
3. `LogisticRegression` learns the category associated with those features.
4. The model predicts the category and probability for a new product.
5. The confirmed or corrected example is saved to `products.csv`.

At least two distinct categories must exist in `products.csv` before the model can be trained.

## Data Format

Add training examples as rows in `products.csv`:

```csv
product_name,description,category
Wireless Keyboard,Compact keyboard with Bluetooth connectivity,Electronics
Ceramic Mug,Coffee mug for hot and cold drinks,Kitchen
```

Keep category names consistent. Similar category spellings can cause the model to treat them as separate classes.

## Notes

- Confidence is a model probability, not a guarantee of correctness.
- A low-confidence prediction should be reviewed before saving.
- The current implementation retrains on the complete CSV in memory and does not maintain a separate train/test split.
- The Streamlit interface trains on startup and saves feedback to the CSV; restart the app after saving to retrain the running in-memory model.

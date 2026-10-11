import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

CSV_FILE = Path("products.csv")

st.title("Product Category Classifier")

st.write("Predict and correct product categories using Machine Learning.")

def train_model(data):
        x=(data["product_name"].astype(str) + " " + data["description"].astype(str))
        y=data["category"].astype(str).str.strip()
        
        '''
         Code	Meaning
         Pipeline([...])	Connects the steps into one workflow
         TfidfVectorizer(...)	Converts text into numerical features
         ngram_range=(1, 2)	Uses single words and two-word phrases
         LogisticRegression(...)	Learns to classify products
         max_iter=1000	Sets the maximum optimization iterations
         model.fit(X, y)	Trains the pipeline
         model.predict(text)	Predicts categories for new text
        '''
        
        model=Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2 ))),
            ("classifier", LogisticRegression(max_iter=1000))
        ])
        model.fit(x,y)
        return model

df=pd.read_csv(CSV_FILE)
df=df.dropna(subset=["product_name", "description", "category"])

if df["category"].nunique() < 2:
    st.error("Add products from at least two categories.")
    st.stop()

model = train_model(df)

with st.form("product_form"):
    name = st.text_input("Product name")
    description = st.text_area("Product description")
    submitted = st.form_submit_button("Predict category")

if submitted:
    if not name.strip() or not description.strip():
        st.warning("Enter both product name and description.")
    else:
        text = name + " " + description
        prediction = model.predict([text])[0]
        probabilities = model.predict_proba([text])[0]
        confidence = max(probabilities)

        st.session_state["product"] = {
            "name": name.strip(),
            "description": description.strip(),
            "prediction": prediction,
            "confidence": confidence
        }

if "product" in st.session_state:
    product = st.session_state["product"]

    st.subheader("Prediction")
    st.write("Suggested category:", product["prediction"])
    st.write(f"Model confidence: {product['confidence']:.1%}")

    if product["confidence"] < 0.45:
        st.warning("Low confidence: please review the category.")

    with st.form("feedback_form"):
        correct = st.radio(
            "Is the suggested category correct?",
            ["Yes", "No"]
        )

        categories = sorted(df["category"].unique())
        category = st.selectbox(
            "Correct category",
            categories + ["Add a new category"]
        )

        new_category = ""
        if category == "Add a new category":
            new_category = st.text_input("Enter new category name")

        save = st.form_submit_button("Confirm and save")

    if save:
        if correct == "Yes":
            final_category = product["prediction"]
        elif category == "Add a new category":
            final_category = new_category.strip()
        else:
            final_category = category

        if not final_category:
            st.error("Please enter a category.")
        else:
            new_row = pd.DataFrame([{
                "product_name": product["name"],
                "description": product["description"],
                "category": final_category
            }])

            updated = pd.concat([df, new_row], ignore_index=True)
            updated.to_csv(CSV_FILE, index=False)

            st.cache_resource.clear()
            st.session_state.pop("product", None)

            st.success(
                f"Saved under '{final_category}'. "
                "The updated dataset will be used for retraining."
            )
            st.rerun()

st.subheader("Existing products")
st.dataframe(df, use_container_width=True)

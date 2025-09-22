import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.title("RBC Confidence Viewer (Interactive)")

st.markdown("""
This script visualizes classifier and cleaner confidence values.
- **High confidence** → close to 1
- **Low confidence** → close to 0.5 (borderline)
- Use the checkbox to filter only **reliable sequences**.
""")

# Generate mock data
n = 200
df = pd.DataFrame({
    "filename": [f"cell_{i}.png" for i in range(n)],
    "predicted class": np.random.choice(["TT", "non-TT"], size=n),
    "prediction confidence": np.random.rand(n) * 0.5 + 0.5,  # scale 0.5–1 for realism
    "cleaner class": np.random.choice(["reliable", "unreliable"], size=n),
    "cleaner confidence": np.random.rand(n) * 0.5 + 0.5
})

# Optional filter for reliable sequences
filter_reliable = st.checkbox("Show only reliable sequences", value=False)
if filter_reliable:
    df = df[df["cleaner class"] == "reliable"]

st.subheader("Preview of Data")
st.dataframe(df.head())

# Classifier confidence histogram
st.subheader("Classifier Confidence Histogram")
fig_hist = px.histogram(
    df,
    x="prediction confidence",
    color="predicted class",
    nbins=20,
    title="Classifier Confidence by Predicted Class",
    color_discrete_map={"TT": "green", "non-TT": "blue"}
)
st.plotly_chart(fig_hist)

# Cleaner vs Classifier confidence scatter plot
st.subheader("Cleaner vs Classifier Confidence Scatter Plot")
fig_scatter = px.scatter(
    df,
    x="cleaner confidence",
    y="prediction confidence",
    color="predicted class",
    size="prediction confidence",  # larger points = higher confidence
    opacity=0.7,
    title="Cleaner vs Classifier Confidence",
    color_discrete_map={"TT": "green", "non-TT": "blue"}
)
st.plotly_chart(fig_scatter)

"""
Simple Streamlit app for Exploratory Data Analysis (EDA) on the Iris dataset.

Features:
- Load Iris dataset from scikit-learn
- Display first rows and summary statistics
- Let user select numeric columns
- Show histogram and scatter plot (Plotly)

Designed for use in GitHub Codespaces.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.datasets import load_iris


def load_iris_dataframe() -> pd.DataFrame:
    """Load the Iris dataset and return as a pandas DataFrame.

    The column names come from `feature_names` and a human-readable
    `target` column contains the species name.
    """
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    # add a categorical target column with species names
    df["target"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df


def main() -> None:
    """Main Streamlit app function."""
    st.set_page_config(page_title="Iris EDA", layout="wide")
    st.title("Iris Dataset — Exploratory Data Analysis")

    st.write("This app loads the Iris dataset from scikit-learn and provides simple EDA tools.")

    # Load data
    df = load_iris_dataframe()

    # Data preview
    st.header("Data preview")
    st.write("First five rows of the dataset:")
    st.dataframe(df.head())

    # Summary statistics
    st.header("Summary statistics")
    st.write("Numeric summary (count, mean, std, min, max, etc.):")
    st.dataframe(df.describe())

    # Numeric columns selection
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    st.sidebar.header("Plot settings")
    selected_columns = st.sidebar.multiselect(
        "Select numeric columns for plotting:", numeric_columns, default=numeric_columns[:2]
    )

    if not selected_columns:
        st.warning("Select at least one numeric column from the sidebar to show plots.")
        return

    # Histogram
    st.header("Histogram")
    histogram_column = st.selectbox("Choose column for histogram:", selected_columns, index=0)
    fig_hist = px.histogram(
        df,
        x=histogram_column,
        color="target",
        marginal="box",
        nbins=30,
        title=f"Histogram of {histogram_column}",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # Scatter plot (requires at least two columns)
    st.header("Scatter plot")
    if len(selected_columns) >= 2:
        x_axis = st.selectbox("X axis:", selected_columns, index=0)
        y_axis = st.selectbox("Y axis:", selected_columns, index=1)
        fig_scatter = px.scatter(
            df,
            x=x_axis,
            y=y_axis,
            color="target",
            title=f"{y_axis} vs {x_axis}",
            hover_data=df.columns,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("Select two or more numeric columns to enable the scatter plot.")


if __name__ == "__main__":
    main()

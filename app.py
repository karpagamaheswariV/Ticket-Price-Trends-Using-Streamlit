import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import os
import io

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Flight Data Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Flight Data Analytics Dashboard")
st.markdown("Interactive dashboard for synthetic flight data generated from Wikipedia airport data.")

# ----------------------------
# GENERATE DATA IF MISSING
# ----------------------------
def generate_dataset(file_path="raw_data.csv"):
    departure_cities = ["Atlanta", "Beijing", "Dubai", "Los Angeles", "Tokyo", "Chicago",
                        "London", "Paris", "Dallas", "Hong Kong", "Shanghai", "Amsterdam"]
    df = pd.DataFrame({"departure_city": departure_cities})
    while df.shape[0] < 100:
        df = pd.concat([df, df], ignore_index=True)
    df = df.head(100)

    airlines = ["Delta", "United", "American", "Southwest", "Spirit", "JetBlue",
                "Air India", "IndiGo", "Vistara", "Emirates", "Qatar Airways", "British Airways"]
    flight_numbers = [f"{i:03d}" for i in range(100, 999)]
    df["airline"] = [random.choice(airlines) for _ in range(len(df))]
    df["flight_number"] = [random.choice(flight_numbers) for _ in range(len(df))]
    df["title_name"] = df["airline"] + " F" + df["flight_number"]

    df["flight_class"] = [random.choice(["Economy", "Premium Economy", "Business", "First Class"])
                          for _ in range(len(df))]

    def generate_price(fc):
        if fc == "Economy": return round(random.uniform(150, 400), 2)
        elif fc == "Premium Economy": return round(random.uniform(401, 800), 2)
        elif fc == "Business": return round(random.uniform(1200, 3500), 2)
        else: return round(random.uniform(4000, 8000), 2)
    df["price_usd"] = df["flight_class"].apply(generate_price)

    def generate_rating(fc):
        if fc in ["Business", "First Class"]: return round(random.uniform(4.0, 5.0), 1)
        else: return round(random.uniform(3.0, 4.5), 1)
    df["rating"] = df["flight_class"].apply(generate_rating)

    df["status"] = [random.choice(["Available", "Limited Seats", "Sold Out"]) for _ in range(len(df))]

    cities = departure_cities
    df["arrival_city"] = [random.choice([c for c in cities if c != dc]) for dc in df["departure_city"]]

    df["days_until_departure"] = [random.randint(1, 90) for _ in range(len(df))]

    columns_to_keep = [
        "title_name", "price_usd", "status", "rating", "flight_class",
        "airline", "flight_number", "departure_city", "arrival_city", "days_until_departure"
    ]
    df_final = df[columns_to_keep]
    df_final = df_final.drop_duplicates(subset=["title_name", "departure_city", "arrival_city"]).reset_index(drop=True)
    df_final.to_csv(file_path, index=False)
    return df_final

# ----------------------------
# LOAD DATA
# ----------------------------
data_file = "raw_data.csv"
if os.path.exists(data_file):
    df = pd.read_csv(data_file)
else:
    st.warning("raw_data.csv not found. Generating synthetic dataset...")
    df = generate_dataset(data_file)
    st.success("Synthetic dataset generated successfully!")

# ----------------------------
# SIDEBAR NAVIGATION
# ----------------------------
st.sidebar.header("Navigation")
section = st.sidebar.radio("Go to:", ["Dataset Overview", "Visualizations", "Insights"])

st.sidebar.header("Filters")
selected_class = st.sidebar.multiselect("Flight Class", df['flight_class'].unique(), default=df['flight_class'].unique())
selected_status = st.sidebar.multiselect("Availability Status", df['status'].unique(), default=df['status'].unique())
selected_airline = st.sidebar.multiselect("Airline", df['airline'].unique(), default=df['airline'].unique())

df_filtered = df[
    (df['flight_class'].isin(selected_class)) &
    (df['status'].isin(selected_status)) &
    (df['airline'].isin(selected_airline))
]

# ----------------------------
# DATASET OVERVIEW
# ----------------------------
if section == "Dataset Overview":
    st.subheader("Dataset Preview")
    st.dataframe(df_filtered)

    st.subheader("Dataset Information")
    buffer = io.StringIO()
    df_filtered.info(buf=buffer)
    st.text(buffer.getvalue())

    st.subheader("Shape of Dataset")
    st.write(df_filtered.shape)

    st.subheader("Missing Values")
    st.write(df_filtered.isnull().sum())

    st.subheader("Descriptive Statistics")
    st.dataframe(df_filtered.describe(include='all'))

# ----------------------------
# VISUALIZATIONS
# ----------------------------
elif section == "Visualizations":
    st.subheader("Visual Analysis")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig_size = (8,5)  # Consistent size for all plots

    # 1. Average Price by Class
    st.write("Average Ticket Price by Flight Class")
    fig, ax = plt.subplots(figsize=fig_size)
    sns.barplot(x='flight_class', y='price_usd', data=df_filtered, palette='Set2', ax=ax)
    st.pyplot(fig)

    # 2. Rating Distribution
    st.write("Rating Distribution")
    fig, ax = plt.subplots(figsize=fig_size)
    sns.histplot(df_filtered['rating'], bins=10, kde=True, color='teal', ax=ax)
    st.pyplot(fig)

    # 3. Price Distribution by Class
    st.write("Price Distribution by Class")
    fig, ax = plt.subplots(figsize=fig_size)
    sns.boxplot(x='flight_class', y='price_usd', data=df_filtered, palette='coolwarm', ax=ax)
    st.pyplot(fig)

    # 4. Availability count
    st.write("Availability Status Count")
    fig, ax = plt.subplots(figsize=fig_size)
    sns.countplot(x='status', data=df_filtered, palette='pastel', ax=ax)
    st.pyplot(fig)

    # 5. Airline rating
    st.write("Airline-wise Average Ratings")
    avg_rating = df_filtered.groupby("airline")["rating"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=fig_size)
    sns.barplot(x=avg_rating.values, y=avg_rating.index, palette='viridis', ax=ax)
    st.pyplot(fig)

    # 6. Correlation matrix
    st.write("Correlation Matrix")
    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(df_filtered[["price_usd", "rating", "days_until_departure"]].corr(), annot=True, cmap="magma", ax=ax)
    st.pyplot(fig)

    # 7. Days vs Price
    st.write("Days Until Departure vs Price")
    fig, ax = plt.subplots(figsize=fig_size)
    sns.scatterplot(x='days_until_departure', y='price_usd', hue='flight_class',
                    data=df_filtered, palette='Spectral', s=70, ax=ax)
    st.pyplot(fig)

# ----------------------------
# INSIGHTS
# ----------------------------
elif section == "Insights":
    st.subheader("Key Insights")
    st.write(f"Most common flight class: {df_filtered['flight_class'].mode()[0]}")
    st.write(f"Most common status: {df_filtered['status'].mode()[0]}")
    st.write(f"Average ticket price: ${df_filtered['price_usd'].mean():.2f}")
    st.write(f"Highest rated airline: {df_filtered.groupby('airline')['rating'].mean().idxmax()}")
    st.write(f"Lowest rated airline: {df_filtered.groupby('airline')['rating'].mean().idxmin()}")
    st.success("Insights generated successfully.")

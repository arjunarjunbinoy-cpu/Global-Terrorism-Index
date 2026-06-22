import streamlit as st
import pandas as pd
import kagglehub
import os
import matplotlib.pyplot as plt
import pydeck as pdk
from sklearn.linear_model import LinearRegression
import numpy as np

# Page config
st.set_page_config(page_title="Terrorism Dashboard", layout="wide")

# ---------------- LANDING PAGE ---------------- #

if "start_app" not in st.session_state:
    st.session_state.start_app = False

def landing_page():
    st.title("🌍 Global Peace & Unity")

    st.markdown("### ✨ Unity is Strength")

    st.info(
        "Violence divides humanity. True strength lies in unity, compassion, and understanding. "
        "A peaceful world is built not through fear, but through collective humanity."
    )

    st.markdown("---")

    st.write("This dashboard provides analytical insights into global terrorism trends to promote awareness and understanding.")

    if st.button("Enter Dashboard"):
        st.session_state.start_app = True
        st.rerun()

if not st.session_state.start_app:
    landing_page()
    st.stop()

# ---------------- DASHBOARD ---------------- #

st.markdown("## 🌍 Global Terrorism Intelligence Dashboard")
st.caption("Analytical insights on global terrorism patterns")

# Load data
@st.cache_data
def load_data():
    path = kagglehub.dataset_download("START-UMD/gtd")
    file_path = os.path.join(path, "globalterrorismdb_0718dist.csv")
    
    df = pd.read_csv(file_path, encoding='latin1')
    df = df[['iyear','country_txt','attacktype1_txt','nkill','latitude','longitude']]
    df.columns = ['Year','Country','AttackType','Killed','Latitude','Longitude']
    
    df['Killed'] = df['Killed'].fillna(0)
    df = df.dropna(subset=['Latitude','Longitude'])
    
    return df

df = load_data()

# Sidebar
st.sidebar.title("⚙️ Control Panel")

countries = st.sidebar.multiselect(
    "Select Countries",
    df['Country'].unique(),
    default=[df['Country'].unique()[0]]
)

year_range = st.sidebar.slider(
    "Year Range",
    int(df['Year'].min()),
    int(df['Year'].max()),
    (2000, 2015)
)

attack_type = st.sidebar.selectbox(
    "Attack Type",
    ["All"] + list(df['AttackType'].unique())
)

# Filter
filtered_df = df[df['Country'].isin(countries)]
filtered_df = filtered_df[
    (filtered_df['Year'] >= year_range[0]) &
    (filtered_df['Year'] <= year_range[1])
]

if attack_type != "All":
    filtered_df = filtered_df[filtered_df['AttackType'] == attack_type]

# KPI
st.subheader("📊 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("🚨 Total Attacks", f"{len(filtered_df):,}")
col2.metric("☠️ Total Casualties", f"{int(filtered_df['Killed'].sum()):,}")
col3.metric("🌐 Countries Affected", filtered_df['Country'].nunique())

# Trend
st.subheader("📈 Country Comparison")

compare = filtered_df.groupby(['Year','Country']).size().unstack()
st.line_chart(compare)

# Attack types
st.subheader("📊 Attack Type Distribution")

attack_counts = filtered_df['AttackType'].value_counts().head(5)
st.bar_chart(attack_counts)

# Prediction
st.subheader("🤖 Future Prediction")

yearly = df.groupby('Year').size().reset_index()
X = yearly[['Year']]
y = yearly[0]

model = LinearRegression()
model.fit(X, y)

future_years = np.array([[2025],[2030]])
predictions = model.predict(future_years)

st.write(f"2025 → {int(predictions[0])} attacks")
st.write(f"2030 → {int(predictions[1])} attacks")

# ---------------- MAP ---------------- #

show_map = st.toggle("Show Map")

map_data = filtered_df[['Latitude','Longitude','AttackType','Killed','Year']].dropna()
map_data = map_data.fillna(0)

# 🎨 Color function
def get_color(killed):
    if killed > 50:
        return [255, 0, 0, 180]
    elif killed > 10:
        return [255, 140, 0, 160]
    else:
        return [255, 255, 0, 140]

map_data["color"] = map_data["Killed"].apply(get_color)

# 📏 Size
map_data["radius"] = map_data["Killed"].apply(lambda x: max(5000, x * 1000))

if show_map:

    st.subheader("🌍 Geospatial Distribution")

    map_type = st.radio("Select Map Type", ["Points", "Heatmap"])

    view_state = pdk.ViewState(latitude=20, longitude=0, zoom=1.5)

    if map_type == "Points":

        st.markdown("""
        **Legend:**
        - 🔴 High Impact  
        - 🟠 Medium Impact  
        - 🟡 Low Impact  
        """)

        layer = pdk.Layer(
            "ScatterplotLayer",
            data=map_data.sample(min(500, len(map_data))),
            get_position=["Longitude", "Latitude"],
            get_fill_color="color",
            get_radius="radius",
            pickable=True,
        )

    else:
        layer = pdk.Layer(
            "HeatmapLayer",
            data=map_data,
            get_position=["Longitude", "Latitude"],
            get_weight=1,
        )

    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={
            "text": "Year: {Year}\nAttack: {AttackType}\nKilled: {Killed}"
        }
    ))

# Download
st.subheader("📥 Download Data")

st.download_button(
    "Download Filtered Data",
    filtered_df.to_csv(index=False),
    file_name="terrorism_data.csv"
)
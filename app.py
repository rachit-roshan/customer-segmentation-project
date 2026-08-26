import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation Dashboard")
st.caption("Behavioral and demographic customer segmentation using K-Means clustering")

@st.cache_data
def load_data():
    return pd.read_csv("customers.csv")

@st.cache_data
def segment_customers(data, n_clusters):
    feature_cols = [
        "Age",
        "AnnualIncome",
        "PurchaseFrequency",
        "AverageOrderValue",
        "TotalSpend",
        "WebsiteVisitsPerMonth",
        "DiscountUsagePct",
        "RecencyDays",
        "SatisfactionScore"
    ]

    X = data[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)

    result = data.copy()
    result["Cluster"] = labels

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X_scaled)
    result["PCA1"] = components[:, 0]
    result["PCA2"] = components[:, 1]

    return result, model, scaler, pca, X_scaled

df = load_data()

st.sidebar.header("⚙️ Segmentation Controls")
k = st.sidebar.slider("Number of customer segments", 2, 8, 4)

segmented, model, scaler, pca, X_scaled = segment_customers(df, k)

# KPI calculations
total_customers = len(segmented)
total_revenue = segmented["TotalSpend"].sum()
avg_spend = segmented["TotalSpend"].mean()
avg_satisfaction = segmented["SatisfactionScore"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{total_customers:,}")
c2.metric("Total Spend", f"₹{total_revenue:,.0f}")
c3.metric("Avg. Customer Spend", f"₹{avg_spend:,.0f}")
c4.metric("Avg. Satisfaction", f"{avg_satisfaction:.2f}/5")

st.divider()

# -----------------------------
# Cluster summary
# -----------------------------
st.subheader("🎯 Customer Segment Summary")

summary = segmented.groupby("Cluster").agg(
    Customers=("CustomerID", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Income=("AnnualIncome", "mean"),
    Avg_Purchase_Frequency=("PurchaseFrequency", "mean"),
    Avg_Order_Value=("AverageOrderValue", "mean"),
    Avg_Total_Spend=("TotalSpend", "mean"),
    Avg_Recency=("RecencyDays", "mean"),
    Avg_Satisfaction=("SatisfactionScore", "mean")
).reset_index()

summary["Customer_%"] = summary["Customers"] / total_customers * 100

# Give clusters readable business names based on spend + frequency + recency.
rank_score = (
    summary["Avg_Total_Spend"].rank(pct=True)
    + summary["Avg_Purchase_Frequency"].rank(pct=True)
    + (1 - summary["Avg_Recency"].rank(pct=True))
) / 3

labels = {}
ordered = summary.assign(BusinessScore=rank_score).sort_values("BusinessScore").Cluster.tolist()
names = ["Low Value / At Risk", "Occasional Customers", "Regular Customers", "High Value Customers",
         "Premium Customers", "Growth Potential", "Loyal Customers", "Emerging Customers"]
for i, cluster in enumerate(ordered):
    labels[cluster] = names[min(i, len(names)-1)]

summary["Segment"] = summary["Cluster"].map(labels)

display_summary = summary.copy()
for col in ["Avg_Age", "Avg_Income", "Avg_Purchase_Frequency", "Avg_Order_Value",
            "Avg_Total_Spend", "Avg_Recency", "Avg_Satisfaction", "Customer_%"]:
    display_summary[col] = display_summary[col].round(2)

st.dataframe(
    display_summary[
        ["Cluster", "Segment", "Customers", "Customer_%", "Avg_Age",
         "Avg_Income", "Avg_Purchase_Frequency", "Avg_Order_Value",
         "Avg_Total_Spend", "Avg_Recency", "Avg_Satisfaction"]
    ],
    use_container_width=True,
    hide_index=True
)

# -----------------------------
# Visualizations
# -----------------------------
st.subheader("📈 Segment Visualizations")

left, right = st.columns(2)

with left:
    fig1 = px.scatter(
        segmented,
        x="AnnualIncome",
        y="TotalSpend",
        color="Cluster",
        hover_data=["CustomerID", "Age", "PurchaseFrequency", "PreferredCategory"],
        title="Income vs. Total Spend",
        labels={
            "AnnualIncome": "Annual Income (₹)",
            "TotalSpend": "Total Spend (₹)"
        }
    )
    st.plotly_chart(fig1, use_container_width=True)

with right:
    cluster_counts = segmented["Cluster"].value_counts().sort_index().reset_index()
    cluster_counts.columns = ["Cluster", "Customers"]
    fig2 = px.bar(
        cluster_counts,
        x="Cluster",
        y="Customers",
        color="Cluster",
        title="Customers per Segment"
    )
    st.plotly_chart(fig2, use_container_width=True)

left, right = st.columns(2)

with left:
    fig3 = px.scatter(
        segmented,
        x="PCA1",
        y="PCA2",
        color="Cluster",
        hover_data=["CustomerID", "TotalSpend", "PurchaseFrequency"],
        title="2D Customer Segments (PCA)"
    )
    st.plotly_chart(fig3, use_container_width=True)

with right:
    category_cluster = pd.crosstab(
        segmented["Cluster"], segmented["PreferredCategory"]
    )
    fig4 = px.imshow(
        category_cluster,
        text_auto=True,
        aspect="auto",
        title="Preferred Category by Segment",
        labels={"x": "Preferred Category", "y": "Cluster", "color": "Customers"}
    )
    st.plotly_chart(fig4, use_container_width=True)

# -----------------------------
# Purchase behavior
# -----------------------------
st.subheader("🛒 Purchase Behavior")

behavior = segmented.groupby("Cluster").agg(
    PurchaseFrequency=("PurchaseFrequency", "mean"),
    AverageOrderValue=("AverageOrderValue", "mean"),
    TotalSpend=("TotalSpend", "mean"),
    WebsiteVisits=("WebsiteVisitsPerMonth", "mean"),
    DiscountUsage=("DiscountUsagePct", "mean"),
    Recency=("RecencyDays", "mean")
).reset_index()

fig5 = px.bar(
    behavior.melt(id_vars="Cluster"),
    x="Cluster",
    y="value",
    color="variable",
    barmode="group",
    title="Average Behavioral Characteristics by Segment",
    labels={"value": "Average Value", "variable": "Metric"}
)
st.plotly_chart(fig5, use_container_width=True)

# -----------------------------
# Segment insights
# -----------------------------
st.subheader("💡 Targeted Segment Insights")

for _, row in summary.sort_values("Avg_Total_Spend", ascending=False).iterrows():
    cluster = int(row["Cluster"])
    segment = row["Segment"]
    spend = row["Avg_Total_Spend"]
    freq = row["Avg_Purchase_Frequency"]
    recency = row["Avg_Recency"]

    if spend >= summary["Avg_Total_Spend"].quantile(0.75):
        action = "Reward with loyalty benefits, premium offers and early access."
    elif recency >= summary["Avg_Recency"].quantile(0.75):
        action = "Use re-engagement campaigns and personalized reminders."
    elif freq >= summary["Avg_Purchase_Frequency"].median():
        action = "Encourage repeat purchases with bundles and cross-sell offers."
    else:
        action = "Nurture with personalized recommendations and introductory promotions."

    st.markdown(
        f"**Cluster {cluster} — {segment}:** "
        f"Average spend ₹{spend:,.0f}, purchase frequency {freq:.1f}/period, "
        f"recency {recency:.0f} days. **Recommendation:** {action}"
    )

# -----------------------------
# Model quality
# -----------------------------
st.subheader("🧪 Clustering Quality")

silhouette = silhouette_score(X_scaled, segmented["Cluster"])
st.metric("Silhouette Score", f"{silhouette:.3f}")

st.caption(
    "A higher silhouette score generally indicates better separation between clusters. "
    "For real business use, compare several k values and combine the score with business interpretability."
)

# -----------------------------
# Download
# -----------------------------
st.subheader("⬇️ Export Segmented Customers")

download_df = segmented.copy()
download_df["Segment"] = download_df["Cluster"].map(labels)

st.download_button(
    "Download Segmented CSV",
    download_df.to_csv(index=False).encode("utf-8"),
    "segmented_customers.csv",
    "text/csv"
)

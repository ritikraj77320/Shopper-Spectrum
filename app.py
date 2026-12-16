
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from inference import ShopperSpectrumEngine


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.hero {
    background: linear-gradient(120deg, #172554, #164e63);
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 25px;
    color: white;
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 36px;
}

.hero p {
    color: #cbd5e1;
    margin-top: 10px;
}

.product-card {
    background-color: #172033;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
    color: white;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL ENGINE
# =====================================================

@st.cache_resource
def load_engine():
    return ShopperSpectrumEngine()


@st.cache_data
def load_report(filename):
    return pd.read_csv(REPORT_DIR / filename)


try:
    engine = load_engine()
    summary = engine.get_project_summary()

except Exception as error:
    st.error(f"Unable to load application artifacts: {error}")
    st.stop()


segment_colors = {
    "High-Value": "#2E8B57",
    "Regular": "#3498DB",
    "Occasional": "#F39C12",
    "At-Risk": "#E74C3C"
}

segment_strategies = {

    "High-Value": {
        "description": (
            "Customers with valuable purchasing behaviour "
            "who should be prioritized for retention."
        ),
        "strategies": [
            "Offer exclusive loyalty rewards.",
            "Provide early access to new products.",
            "Offer premium customer support.",
            "Encourage repeat purchases."
        ]
    },

    "Regular": {
        "description": (
            "Customers with established purchasing behaviour "
            "and opportunities for increased engagement."
        ),
        "strategies": [
            "Introduce loyalty programmes.",
            "Provide relevant product recommendations.",
            "Offer personalized discounts.",
            "Encourage cross-selling."
        ]
    },

    "Occasional": {
        "description": (
            "Customers who purchase occasionally and may "
            "benefit from additional engagement."
        ),
        "strategies": [
            "Send targeted promotional offers.",
            "Introduce product bundles.",
            "Provide limited-time discounts.",
            "Encourage more frequent purchases."
        ]
    },

    "At-Risk": {
        "description": (
            "Customers whose purchasing behaviour indicates "
            "a potential need for re-engagement."
        ),
        "strategies": [
            "Launch win-back campaigns.",
            "Offer reactivation discounts.",
            "Collect customer feedback.",
            "Send relevant product updates."
        ]
    }
}


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.title("🛍️ Shopper Spectrum")

    st.caption("AI-Powered Retail Intelligence")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Customer Segmentation",
            "Product Recommendations",
            "Model Analytics"
        ]
    )

    st.divider()

    st.subheader("Project Information")

    st.write("**Domain:** E-Commerce Analytics")
    st.write("**Segmentation:** K-Means")
    st.write("**Recommendation:** Collaborative Filtering")
    st.write("**Similarity:** Cosine Similarity")

    st.divider()

    st.success("Models loaded successfully")

    st.caption("Shopper Spectrum | Version 1.0")


# =====================================================
# PAGE 1: HOME
# =====================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Shopper Spectrum</h1>
        <p>
            Customer Segmentation and Product Recommendations
            in E-Commerce
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Retail Intelligence Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{summary['Total_Customers']:,}"
    )

    c2.metric(
        "Total Products",
        f"{summary['Total_Products']:,}"
    )

    c3.metric(
        "Customer Segments",
        summary["Customer_Segments"]
    )

    c4.metric(
        "Recommendation Records",
        f"{summary['Recommendation_Records']:,}"
    )

    st.divider()

    segment_df = load_report(
        "segment_silhouette_summary.csv"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Distribution")

        fig = px.pie(
            segment_df,
            names="Segment",
            values="Customers",
            hole=0.55,
            color="Segment",
            color_discrete_map=segment_colors
        )

        fig.update_layout(
            template="plotly_dark",
            legend_title_text="Customer Segment"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.subheader("Customers by Segment")

        fig = px.bar(
            segment_df,
            x="Segment",
            y="Customers",
            color="Segment",
            text="Customers",
            color_discrete_map=segment_colors
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    st.subheader("Explore the Application")

    left, right = st.columns(2)

    with left:

        st.info(
            "Customer Segmentation: Predict customer groups "
            "using Recency, Frequency and Monetary values."
        )

    with right:

        st.info(
            "Product Recommendations: Discover five related "
            "products using historical purchase interactions."
        )

    st.subheader("Project Objective")

    st.write(
        "Shopper Spectrum transforms historical e-commerce "
        "transaction data into actionable customer insights "
        "and intelligent product recommendations. The system "
        "supports customer retention, targeted marketing "
        "and product discovery."
    )


# =====================================================
# PAGE 2: CUSTOMER SEGMENTATION
# =====================================================

elif page == "Customer Segmentation":

    st.title("👥 Customer Segmentation")

    st.write(
        "Predict a customer segment using RFM analysis "
        "and the trained K-Means clustering model."
    )

    with st.expander("Understanding RFM Analysis"):

        st.markdown("""
        **Recency:** Number of days since the last purchase.

        **Frequency:** Number of completed purchase orders.

        **Monetary:** Total historical spending in GBP.

        Lower recency means a more recent purchase.
        """)

    with st.form("segmentation_form"):

        c1, c2, c3 = st.columns(3)

        recency = c1.number_input(
            "Recency (Days)",
            min_value=0,
            value=3,
            step=1
        )

        frequency = c2.number_input(
            "Frequency (Orders)",
            min_value=1,
            value=7,
            step=1
        )

        monetary = c3.number_input(
            "Monetary Value (£)",
            min_value=0.01,
            value=4310.00,
            step=10.00,
            format="%.2f"
        )

        predict_button = st.form_submit_button(
            "Predict Customer Segment",
            type="primary",
            width="stretch"
        )

    if predict_button:

        try:

            result = engine.predict_segment(
                recency,
                frequency,
                monetary
            )

            segment = result["Segment"]
            color = segment_colors[segment]

            st.divider()

            st.subheader("Prediction Result")

            st.markdown(
                f"""
                <div style="
                    background-color:{color}22;
                    border:2px solid {color};
                    border-radius:14px;
                    padding:25px;
                    text-align:center;
                ">
                    <p>Predicted Customer Segment</p>
                    <h1 style="color:{color};">
                        {segment}
                    </h1>
                    <p>Cluster ID: {result['Cluster']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            a, b, c = st.columns(3)

            a.metric("Recency", f"{recency} days")
            b.metric("Frequency", f"{frequency} orders")
            c.metric("Monetary", f"£{monetary:,.2f}")

            st.subheader("Customer Profile")

            st.write(
                segment_strategies[segment]["description"]
            )

            st.subheader("Recommended Business Strategies")

            for strategy in segment_strategies[
                segment
            ]["strategies"]:

                st.markdown(f"- {strategy}")

            st.caption(
                "This is an unsupervised cluster assignment, "
                "not a probability of customer churn."
            )

        except ValueError as error:

            st.error(str(error))


# =====================================================
# PAGE 3: PRODUCT RECOMMENDATIONS
# =====================================================

elif page == "Product Recommendations":

    st.title("🛒 Product Recommendations")

    st.write(
        "Discover related products using item-based "
        "collaborative filtering and cosine similarity."
    )

    search_query = st.text_input(
        "Search by product name or stock code",
        placeholder="Example: HEART, CAKESTAND, 85123A"
    )

    matching_products = engine.search_products(
        search_query
    )

    st.caption(
        f"{len(matching_products):,} matching products"
    )

    if matching_products.empty:

        st.warning(
            "No products found. Try another search term."
        )

    else:

        product_options = dict(
            zip(
                matching_products["Display_Name"],
                matching_products["StockCode"]
            )
        )

        selected_product = st.selectbox(
            "Select a Product",
            options=list(product_options.keys())
        )

        selected_code = product_options[selected_product]

        product = engine.get_product(selected_code)

        st.subheader("Selected Product")

        st.write(f"**{product['Description']}**")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Unit Price",
            f"£{product['Average_Unit_Price']:.2f}"
        )

        c2.metric(
            "Total Customers",
            f"{product['Total_Customers']:,}"
        )

        c3.metric(
            "Total Quantity",
            f"{product['Total_Quantity']:,}"
        )

        top_n = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=5,
            value=5
        )

        if st.button(
            "Get Recommendations",
            type="primary",
            width="stretch"
        ):

            try:

                recommendations = engine.recommend_products(
                    selected_code,
                    top_n=top_n
                )

                st.divider()

                st.subheader(
                    f"Top {len(recommendations)} Recommended Products"
                )

                if recommendations.empty:

                    st.warning(
                        "No recommendations are available."
                    )

                for _, row in recommendations.iterrows():

                    with st.container(border=True):

                        st.markdown(
                            f"### #{int(row['Rank'])} "
                            f"{row['Description']}"
                        )

                        a, b, c = st.columns(3)

                        a.metric(
                            "Similarity Score",
                            f"{row['Similarity_Score']:.4f}"
                        )

                        b.metric(
                            "Average Price",
                            f"£{row['Average_Unit_Price']:.2f}"
                        )

                        c.metric(
                            "Customers",
                            f"{int(row['Total_Customers']):,}"
                        )

                        st.progress(
                            float(row["Similarity_Score"])
                        )

                        st.caption(
                            f"Stock Code: {row['StockCode']}"
                        )

                if not recommendations.empty:

                    st.subheader("Similarity Comparison")

                    fig = px.bar(
                        recommendations,
                        x="Similarity_Score",
                        y="Description",
                        orientation="h",
                        color="Similarity_Score",
                        color_continuous_scale="Blues"
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        yaxis={
                            "categoryorder": "total ascending"
                        },
                        showlegend=False
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

                    st.download_button(
                        "Download Recommendations",
                        data=recommendations.to_csv(
                            index=False
                        ),
                        file_name="product_recommendations.csv",
                        mime="text/csv"
                    )

                st.caption(
                    "Similarity scores measure product "
                    "purchase-pattern similarity, not purchase "
                    "probabilities. Prices are historical averages."
                )

            except ValueError as error:

                st.error(str(error))


# =====================================================
# PAGE 4: MODEL ANALYTICS
# =====================================================

elif page == "Model Analytics":

    st.title("📊 Model Analytics")

    st.write(
        "Evaluation results, clustering stability and "
        "recommendation model performance."
    )

    tab1, tab2, tab3 = st.tabs([
        "Customer Segmentation",
        "Recommendation Performance",
        "Model Limitations"
    ])

    with tab1:

        st.subheader("K-Means Clustering Evaluation")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Silhouette Score", "0.3339")
        c2.metric("Davies-Bouldin", "1.0172")
        c3.metric("Calinski-Harabasz", "3345.05")
        c4.metric("Mean ARI", "0.9563")

        segment_df = load_report(
            "segment_silhouette_summary.csv"
        )

        fig = px.bar(
            segment_df,
            x="Segment",
            y="Average_Silhouette",
            color="Segment",
            color_discrete_map=segment_colors,
            text_auto=".3f"
        )

        fig.add_hline(
            y=0.333918,
            line_dash="dash",
            annotation_text="Overall Average"
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            title="Average Silhouette Score by Segment"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.dataframe(
            segment_df,
            width="stretch",
            hide_index=True
        )

        st.info(
            "The clustering model shows moderate separation "
            "and strong stability across random initializations. "
            "87 customers (2.01%) have negative silhouette scores."
        )

    with tab2:

        st.subheader("Recommendation Model Evaluation")

        comparison = load_report(
            "final_recommendation_comparison.csv"
        )

        cf = comparison.loc[
            comparison["Model"] == "Collaborative Filtering"
        ].iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Precision@5",
            f"{cf['Precision_at_5']:.2%}"
        )

        c2.metric(
            "Recall@5",
            f"{cf['Recall_at_5']:.2%}"
        )

        c3.metric(
            "Hit Rate@5",
            f"{cf['Hit_Rate_at_5']:.2%}"
        )

        c4.metric(
            "Catalogue Coverage",
            f"{cf['Catalogue_Coverage_Percentage']:.2f}%"
        )

        metric_columns = [
            "Precision_at_5",
            "Recall_at_5",
            "Hit_Rate_at_5",
            "MRR_at_5",
            "NDCG_at_5"
        ]

        comparison_long = comparison.melt(
            id_vars="Model",
            value_vars=metric_columns,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            comparison_long,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".3f"
        )

        fig.update_layout(
            template="plotly_dark",
            title="Collaborative Filtering vs Popularity Baseline"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True
        )

        st.success(
            "Collaborative filtering outperformed the "
            "popularity baseline across all five ranking "
            "metrics on 3,434 held-out basket queries."
        )

        st.download_button(
            "Download Model Comparison",
            data=comparison.to_csv(index=False),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    with tab3:

        st.subheader("Known Model Limitations")

        st.markdown("""
        - Customer segments have overlapping boundaries.
        - Clustering does not provide supervised accuracy.
        - Recommendations depend on historical interactions.
        - Unseen products have a cold-start problem.
        - Product preferences may change over time.
        - Offline performance does not guarantee online sales.
        - Recall@5 is constrained by large shopping baskets.
        """)

        st.subheader("Future Improvements")

        st.markdown("""
        - Hybrid recommendation systems.
        - Content-based product recommendations.
        - Periodic model retraining.
        - Real-time transaction integration.
        - Online A/B testing.
        """)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
    Shopper Spectrum | AI & Machine Learning Project<br>
    Customer Segmentation and Product Recommendations
</div>
""", unsafe_allow_html=True)

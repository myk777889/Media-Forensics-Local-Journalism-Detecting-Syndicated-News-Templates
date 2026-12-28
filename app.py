import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from src.detect_network import lexical_vectorizer, pos_vectorizer, raw_vectorizer
from src.preprocess import mask_entities_and_numbers, extract_pos_skeleton
from src.scraper import fetch_live_rss_articles, scrape_article_from_url

st.set_page_config(page_title="Pink Slime News Forensics", layout="wide")
st.title("Pink Slime News Forensics Detector")
st.write("Scan live web news feeds or compare live article URLs to detect syndicated, entity-swapped templates.")

tab1, tab2 = st.tabs(["Live Web News Feed Scanner", "Compare Two Live Article URLs"])

# --- TAB 1: LIVE WEB RSS SCANNER ---
with tab1:
    st.subheader("Fetch & Scan Live Articles from the Web")
    col_q, col_n = st.columns([3, 1])
    with col_q:
        query = st.text_input("Search Topic / Beat", value="municipal civic road water India")
    with col_n:
        count = st.slider("Articles to Fetch", min_value=6, max_value=20, value=12)

    if st.button("Fetch Live News & Run Forensics", type="primary"):
        with st.spinner("Fetching live articles from the web..."):
            articles = fetch_live_rss_articles(query, max_articles=count)

        if len(articles) < 2:
            st.warning("Not enough articles returned. Try a broader search query.")
        else:
            df = pd.DataFrame(articles)
            df["masked_text"] = df["text"].apply(mask_entities_and_numbers)

            raw_sim = cosine_similarity(raw_vectorizer().fit_transform(df["text"]))
            masked_sim = cosine_similarity(lexical_vectorizer().fit_transform(df["masked_text"]))

            pairs = []
            for i in range(len(df)):
                for j in range(i + 1, len(df)):
                    pairs.append({
                        "Outlet A": df.loc[i, "outlet"],
                        "Outlet B": df.loc[j, "outlet"],
                        "Raw Similarity (%)": round(float(raw_sim[i, j]) * 100, 1),
                        "Entity-Masked Similarity (%)": round(float(masked_sim[i, j]) * 100, 1),
                        "Template Gain (%)": round(float(masked_sim[i, j] - raw_sim[i, j]) * 100, 1),
                        "Headline A": df.loc[i, "title"],
                        "Headline B": df.loc[j, "title"],
                    })

            pairs_df = pd.DataFrame(pairs).sort_values(by="Entity-Masked Similarity (%)", ascending=False)
            st.success(f"Scanned {len(df)} live articles ({len(pairs_df)} cross-outlet pairs analyzed).")

            st.markdown("### Top Cross-Outlet Structural Matches")
            st.dataframe(pairs_df.head(10), use_container_width=True)

            with st.expander("View All Fetched Live Articles & Masked Previews"):
                st.dataframe(df[["outlet", "title", "masked_text"]], use_container_width=True)

# --- TAB 2: COMPARE TWO LIVE URLS ---
with tab2:
    st.subheader("Compare Any Two Live News URLs")
    u1, u2 = st.columns(2)
    with u1:
        url_a = st.text_input("Article URL A", placeholder="https://example.com")
    with u2:
        url_b = st.text_input("Article URL B", placeholder="https://example.com")

    if st.button("Scrape & Compare URLs"):
        if not url_a or not url_b:
            st.warning("Please enter both URLs.")
        else:
            try:
                with st.spinner("Scraping live webpages..."):
                    text_a = scrape_article_from_url(url_a)
                    text_b = scrape_article_from_url(url_b)

                masked_a = mask_entities_and_numbers(text_a)
                masked_b = mask_entities_and_numbers(text_b)
                pos_a = extract_pos_skeleton(text_a)
                pos_b = extract_pos_skeleton(text_b)

                raw_sim = cosine_similarity(raw_vectorizer().fit_transform([text_a, text_b]))[0, 1]
                masked_sim = cosine_similarity(lexical_vectorizer().fit_transform([masked_a, masked_b]))[0, 1]
                pos_sim = cosine_similarity(pos_vectorizer().fit_transform([pos_a, pos_b]))[0, 1]

                m1, m2, m3 = st.columns(3)
                m1.metric("Raw Text Similarity", f"{raw_sim:.1%}")
                m2.metric("Entity-Masked Similarity", f"{masked_sim:.1%}", delta=f"{(masked_sim - raw_sim):+.1%}")
                m3.metric("Syntactic (POS) Similarity", f"{pos_sim:.1%}")

                if masked_sim > 0.65:
                    st.error("High Structural Overlap: Likely Syndicated or Templated Copy!")
                else:
                    st.success("Articles Appear Independently Written.")

                with st.expander("View Extracted & Entity-Masked Text"):
                    st.write("**Masked Outlet A:**", masked_a[:800] + "...")
                    st.write("**Masked Outlet B:**", masked_b[:800] + "...")
            except Exception as e:
                st.error(f"Could not scrape one of the URLs (some sites block automated requests): {e}")

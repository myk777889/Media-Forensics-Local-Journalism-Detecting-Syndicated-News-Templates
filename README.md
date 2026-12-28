# Pink Slime News Forensics: Detecting Hyper-Local Content Laundering

An NLP forensics pipeline that flags coordinated networks of sham "local" news websites publishing mass-syndicated, entity-swapped templates, plus a Streamlit app for scanning live news.

## Problem

Coordinated media networks launch many regional domains that pose as independent local newspapers. Instead of reporting, they publish one fill-in-the-blanks article and swap only the city, the local official and the statistics. Single-article fake-news classifiers miss this, because each sentence looks plausible. The signal is **structure shared across domains**, which only shows up when articles are compared side by side.

## Method

1. **Entity and number masking** (`src/preprocess.py`). Numbers become `[NUM]` and capitalised names become `[LOC]`, `[PER]`, `[ORG]` or `[ENT]`, keeping titles such as "Commissioner". Two articles that differ only in city, name and figures become identical.
2. **Lexical fingerprinting** (`src/detect_network.py`). TF-IDF over word 1–3-grams of the masked text. Stopwords are kept because transition words form the template's backbone.
3. **Syntactic skeleton** (`src/preprocess.py`). Each sentence becomes a sequence of part-of-speech tags, and TF-IDF runs over tag 2–4-grams. A synonym swap such as "rose" → "climbed" leaves the skeleton unchanged.
4. **Stylometry** (`src/features.py`). Average sentence length, sentence-length variance, type-token ratio and function-word density.
5. **Network scoring** (`src/detect_network.py`). Each article pair gets similarity, template-gain, max-peer and style-difference features. A Random Forest predicts whether the pair belongs to the same template network. Pairs scored at or above 0.5 are linked, and connected components become candidate clusters.

## Quick start

```bash
git clone https://github.com/<your-username>/pink-slime-news-forensics.git
cd pink-slime-news-forensics
pip install -r requirements.txt

python -m unittest discover -s tests -v   # 19 tests
python -m src.detect_network              # train, evaluate, write results/ and models/
streamlit run app.py                      # live scanner (needs internet access)
```

Run every command from the project root. `python -m` is required so the `src` package imports resolve.

To rebuild the sample dataset: `python data/build_sample_dataset.py`.

## The app

- **Tab 1, Live Web News Feed Scanner.** Pulls articles for a search topic from Google News RSS, keeps one article per outlet, and ranks cross-outlet pairs by entity-masked similarity.
- **Tab 2, Compare Two Live Article URLs.** Scrapes two pages and reports raw, masked and POS similarity. Masked similarity above 0.65 is flagged as high structural overlap.

Both tabs use the same vectorizer settings as the trained model (`raw_vectorizer`, `lexical_vectorizer` and `pos_vectorizer` in `src/detect_network.py`).

## Outputs

`python -m src.detect_network` writes:

| File | Contents |
|---|---|
| `models/forensics_clf.joblib` | Classifier, the three fitted vectorizers and the feature list. Load with `joblib.load`, then call `score_articles`. |
| `results/pair_scores.csv` | Every article pair with its similarities, features and predicted probability. |
| `results/detected_clusters.csv` | Candidate clusters, with the known family for checking. |
| `results/ablation.csv` | Mean raw vs entity-masked similarity by pair type. |
| `results/evaluation_by_split.csv` | Held-out metrics for each of 20 article-level splits. |
| `results/metrics_summary.json` | Summary of the above. |

## Results on the bundled sample

The bundled dataset (`data/sample_news_articles.csv`) has 24 articles. These are **synthetic**: outlets, officials and figures are invented. There are two template families of six articles each and twelve independently written local reports.

- **Masking works as designed on this data.** Every same-family pair has masked similarity of 1.000. Raw similarity for the same pairs averages 0.578, so the lift from masking is about 42 points. The earlier notes said "~70%" raw similarity; the measured figure is lower.
- **The benchmark is too easy to rank methods.** Same-family raw similarity ranges from 0.52 to 0.63, and everything else falls below 0.06. Held-out, the Random Forest, the masked-similarity rule and the raw-similarity rule all score precision, recall and F1 of 1.0 across 20 splits. This shows the pipeline separates these families. It does **not** show real-world accuracy.
- **Raw-similarity baseline is unstable.** On the full corpus, same-family raw similarity stays below the app's 0.65 cut-off, so a raw-similarity rule would miss every template pair. Inside the held-out splits, raw similarity for the same pairs rises above 0.65, because the vectorizers are fitted on fewer articles. The 1.0 score for that rule therefore comes from the split, not from raw similarity being reliable.

Before drawing conclusions about accuracy, the benchmark needs hard negatives: real independent articles on the same civic topics that share generic wording, and paraphrased rather than verbatim templates.

## Known limitations

- **No NLTK.** The earlier design used NLTK's `ne_chunk` and POS tagger. Those need resource downloads, which were blocked in the environment this project was finished in. The masking and tagging in `src/preprocess.py` are rule-based and need no data files. They are coarser. For example, a name followed by a comma and an age ("Padma Reddy, 68") is masked as `[ENT]`, not `[PER]`. Consistency across templates matters more for this task than the exact label, but it is a real difference from the original design.
- **The classifier is not used by the app.** The Streamlit app uses the masked-similarity threshold. Only `score_articles` uses the Random Forest. Wiring the classifier into the app is a separate decision.
- **Evaluation caveats.** Held-out splits fit the vectorizers on training articles only, which avoids leakage. The max-peer feature, however, is computed within each split's own article set. The cluster file uses the classifier on the same data it was trained on, so those results are in-sample. The reported metrics are mostly limited by the small, easy benchmark described above.
- **Live scraping is not verified against real sites.** The sandbox used to finish this project blocks outbound news traffic. The HTML extraction and the HTTP path were tested against a local page, but Google News RSS and publisher sites were not reached. Google News links sometimes redirect through a page that needs JavaScript, and the scraper may then find no article text. It skips such pages rather than failing.
- **Short texts.** TF-IDF and stylometry need enough text to be stable. The scraper requires at least 80 words per article.

## Project layout

```
app.py                       Streamlit app (live feed scanner and URL comparison)
src/preprocess.py            Entity/number masking and POS skeletons
src/features.py              Stylometric features
src/detect_network.py        Vectorizers, pair features, Random Forest, clustering, CLI
src/scraper.py               Google News RSS discovery and article text extraction
data/sample_news_articles.csv  Synthetic labelled benchmark (24 articles)
data/build_sample_dataset.py   Regenerates the benchmark
tests/test_pipeline.py       Unit and end-to-end tests
models/                      Trained artifacts (generated)
results/                     Evaluation and detection outputs (generated)
requirements.txt
```

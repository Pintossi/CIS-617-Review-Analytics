# What Argosy Riverside Casino's Guests Are Telling It

Text analytics of Google reviews for **Argosy Riverside Casino** (Riverside, Missouri, near Kansas City; owned by Penn Entertainment; rated 3.4 stars on Google).

Final project for **CIS 617**, Park University, by Samuele Pintossi, December 2026.

## The data

- **108 Google reviews**, collected with the SerpApi Google Maps Reviews API (February 2022 to October 2026).
- **70** include written text. The other 38 give stars only.
- The written reviews average **2.9 stars**, while the star-only reviews average **4.5** (27 of 38 are 5 stars). The text over-represents complaints, which makes it the best place to find problems but not a fair measure of overall satisfaction.

## Methods

The notebook runs one method per unit, in order:

| Unit | Method | Tools |
|---|---|---|
| 2 | Review collection | SerpApi, pandas |
| 3 | Named entity recognition, with manual cleaning | spaCy, displacy |
| 4 | Sentiment analysis | NLTK VADER |
| 5 | Topic modeling | scikit-learn TF-IDF + LDA |
| 6 | Extractive and abstractive summarization | pytextrank (TextRank), Pegasus (`google/pegasus-xsum`) |
| 7 | Retrieval-augmented generation (RAG) | sentence-transformers (`all-MiniLM-L6-v2`), Qwen2.5-3B-Instruct |

## Main findings

**Five business problems:**
1. Dirty, broken hotel rooms. 5 guests describe them, and the topic "rude staff and dirty, broken rooms" is the closest theme for 11 of the 21 most negative reviews.
2. Rude staff and inconsistent comps at the front desk, the Bonus Desk and among casino hosts.
3. Reservation and billing errors.
4. Slot payouts and value. The only two reviews that name a competitor (Ameristar, Harrah's, Bally's, Hollywood Casino) both give 1 star.
5. Thin service on the floor: few cocktail servers and open tables, closed restaurants, no truck parking.

**What each method showed:**
- **Sentiment** agrees with the stars only in part (Spearman 0.59). It separates 4–5 stars from 1–3 stars, but 7 of the 27 one-star reviews read as positive.
- **Topic modeling** shows that staff and cleanliness drive both the worst and the best reviews.
- **Summarization and RAG** surface the reasons in the guests' own words, but need checking:
  - only 7 of 20 Pegasus summaries were faithful;
  - RAG miscounted the dirty-room complaints.

## How to run it

1. Open `notebook/Argosy_Review_Analytics.ipynb` in Google Colab.
2. In Step 1, set `path` to a Google Drive folder.
3. Get the data. Either:
   - put your own SerpApi key in place of `YOUR_SERPAPI_KEY` in Steps 2 and 3 to download fresh reviews, or
   - copy `data/reviews.csv` into that Drive folder and skip the download.
4. For Units 6 and 7, switch to a GPU: *Runtime ▸ Change runtime type ▸ T4 GPU*. The first run downloads the Pegasus and Qwen models (about 2 GB and 6 GB).

## Files

| File | Contents |
|---|---|
| `notebook/Argosy_Review_Analytics.ipynb` | Units 2–7 with all outputs and written findings |
| `data/reviews.csv` | The 108 reviews. Reviewer names, profile links and photos are removed |
| `data/reviews_sentiment.csv` | The same reviews with VADER scores (`sentiment_neg`, `sentiment_neu`, `sentiment_pos`, `sentiment_compound`) |

The notebook also creates `name_entities.csv`, `review_summaries.csv` and `reviews_sentiment.csv` in the Drive folder when it runs.

**Note on review counts:** Units 2–6 use the snapshot in `data/reviews.csv` (70 written reviews). The Unit 7 outputs were run later on a refreshed file with 73 written reviews, so the review numbers cited in Unit 7 differ by 3 from the earlier units.

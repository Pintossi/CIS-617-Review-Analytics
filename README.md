# What Argosy Riverside Casino's Guests Are Telling It

**A text analytics report on 113 Google reviews.**
CIS 617 final project, Park University. Samuele Pintossi, December 2026.

The full analysis is in [`notebook/CIS617_Argosy_Review_Analytics.ipynb`](notebook/CIS617_Argosy_Review_Analytics.ipynb). Every number, table and chart in this report comes from that notebook's outputs.

## Contents

1. [The business](#1-the-business)
2. [The review dataset](#2-the-review-dataset)
3. [Executive summary](#3-executive-summary)
   - [3.1 Collection, descriptive statistics and bag of words](#31-collection-descriptive-statistics-and-bag-of-words-steps-14)
   - [3.2 Named entity recognition](#32-named-entity-recognition-steps-511)
   - [3.3 Sentiment analysis](#33-sentiment-analysis-steps-1216)
   - [3.4 Topic modeling](#34-topic-modeling-steps-1723)
   - [3.5 Text summarization](#35-text-summarization-steps-2430)
   - [3.6 Retrieval-augmented generation (RAG)](#36-retrieval-augmented-generation-rag-steps-3241)
4. [Text analytics together with numerical analysis](#4-text-analytics-together-with-numerical-analysis)
5. [Conclusion: operational steps for the business](#5-conclusion-operational-steps-for-the-business)
6. [Repository and how to run it](#6-repository-and-how-to-run-it)

---

## 1. The business

**Argosy Riverside Casino** is a casino-hotel at 777 Argosy Casino Pkwy, Riverside, Missouri, next to Kansas City. It is owned by **Penn Entertainment**.

From the reviews themselves, the property includes:
- a **casino floor** with slot machines, video poker and table games (blackjack, roulette, craps);
- a **hotel**, with a spa listed but, according to one guest, not staffed;
- **restaurants and bars**: Hoos House, a new reservation-only restaurant, a sports book restaurant, a buffet (closed at the time of some reviews) and the HOPS bar;
- the **Bonus Desk** and the **PENN Play** rewards program, which gives players comps such as free rooms, food and slot play.

On Google Maps the property has two listings:

| Listing | Rating | Reviews |
|---|---|---|
| Argosy Casino & Hotel | 4.1 | 10,163 |
| **Argosy Riverside Casino** (analyzed) | **3.5** | **114** |

The assignment called for a Kansas City business with at least 100 reviews and a rating of about 3 to 3.5, so this report analyzes the **Argosy Riverside Casino** listing.

## 2. The review dataset

The reviews were downloaded with the **SerpApi Google Maps Reviews API**, newest first, in 12 pages of about 10 reviews each.

| | |
|---|---|
| Reviews downloaded | **113** (of 114 on Google) |
| Period | February 2022 to November 2026 |
| Reviews with written text | **73** |
| Star-only reviews | **40** |
| Average rating, all reviews | **3.47** |
| Average rating, written reviews | **2.93** |
| Average rating, star-only reviews | **4.45** (28 of 40 are 5 stars) |
| Length of written reviews | median 21 words, mean 40, longest 226 |

Each review has a star rating (1–5), a date, the review text (`snippet`), a unique `review_id`, a like count and the reviewer's public profile. The profile fields were not used in the analysis.

The ratings are **polarized**: 50 five-star and 29 one-star reviews, with few in between.

![Rating distribution](images/01_rating_distribution.png)

Reviews arrive at one to five a month, and more often since mid-2025, with up to 7 in one month in 2026.

![Reviews per month](images/02_reviews_per_month.png)

Most written reviews are short, but a few complaints run to 150–226 words.

![Review length](images/03_review_length.png)

**The most important fact about this dataset:** guests who write text are much less satisfied (2.93 stars) than guests who only click a rating (4.45 stars). **The text over-represents complaints.** That makes it the best place to find problems, but not a fair measure of overall satisfaction.

---

## 3. Executive summary

The notebook applies six text analytics methods to the same reviews, one per unit. Each answers a different question:

| Steps | Method | Question it answers | Main finding |
|---|---|---|---|
| 1–4 | Collection, descriptive statistics, bag of words | How many reviews, how good, what words? | Polarized ratings; "room" is the second most common word after "casino" |
| 5–11 | Named entity recognition (spaCy) | Who and what do guests name? | Competitors are named only in 1-star reviews; staff are named only in praise |
| 12–16 | Sentiment analysis (NLTK VADER) | How do guests feel? | Text sentiment separates 1–3 from 4–5 stars (Spearman 0.59) |
| 17–23 | Topic modeling (TF-IDF + LDA) | What do guests talk about? | Negative reviews are dominated by dirty, broken hotel rooms |
| 24–30 | Summarization (TextRank, Pegasus) | What is each long review saying? | TextRank is reliable; Pegasus invents details in 8 of 20 summaries |
| 32–41 | Retrieval-augmented generation (RAG) | Can a manager ask the reviews questions? | Yes, with citations, but a person must check them and it cannot count |

**Overall result:** the reviews point to five problems:
1. **dirty and broken hotel rooms**, the largest;
2. **rude staff and inconsistent comps** at the front desk, the Bonus Desk and among the hosts;
3. **reservation and billing errors**;
4. **slot payouts that feel too low**;
5. **thin service on the floor**: few cocktail servers and open tables, closed restaurants, and no truck parking.

The first two are fully under management's control. The same topics, **cleanliness and staff**, also lead the praise in the best reviews.

### 3.1 Collection, descriptive statistics and bag of words (Steps 1–4)

**What was done.**
- Found the right Google Place ID.
- Downloaded all reviews and saved them as `reviews.csv`.
- Described the ratings, dates and review lengths.
- Counted the most common words after removing English stopwords (a "bag of words").

**Results.** The descriptive statistics are in Section 2. The ten most frequent words are:

![Top 10 words](images/04_top_words.png)

**What it means.**
- *Casino* is the most frequent word, but **room is second**, ahead of *play* and *slots*. Guests talk about the hotel almost as much as the gaming floor, even though the listing is for the casino.
- A bag of words cannot read context. "Not clean" counts as *clean*, and "room" counts the same in a 1-star and a 5-star review. It shows **what** guests talk about, not **how** they feel; Steps 12–23 address that.

**How it can be applied.**
- Treat the hotel as a core part of the guest experience, not a side business: room quality shapes the casino's reputation.
- The polarized ratings mean small operational fixes can move guests from the "1-star" to the "5-star" group.

### 3.2 Named entity recognition (Steps 5–11)

**What was done.**
- spaCy's `en_core_web_sm` model tagged every person, place, company, date and amount in the reviews, and displacy highlighted them.
- Every result was checked by hand, then cleaned (Step 9):
  - 16 false entities removed, such as capitalized ordinary words like "Roulette", "Hotel" and "Buffet", and all-caps emphasis;
  - different spellings merged (KC → Kansas City);
  - wrong categories fixed;
  - 4 missed names added (PENN Play, HOPS, Dragon Link, lower-case "argosy").
- A business-specific category was added: own business, own venue, competitor, place, person, date, number.
- Saved as `name_entities.csv`.

**Results.**

| | |
|---|---|
| Entities found by spaCy | 92 |
| After manual cleaning | **80** |
| Reviews with at least one entity | **34 of 73 (47%)** |
| Distinct entities | 57 |
| Reviews naming a competitor | 2 (Ameristar, Harrah's, Bally's, Hollywood Casino) |
| Reviews naming a staff member | 1 (Mardeneli, a restaurant host) |

![Entities by spaCy category](images/05_entities_by_category.png)

![Entities by business category](images/06_entities_by_business_category.png)

![Top 15 named entities](images/07_top_named_entities.png)

**What it means.**
- **Most entities are numbers and dates** (CARDINAL, DATE, MONEY): guests describe *how much* they spent or lost ($500, $1500, "289 spins") and *when* it happened.
- **Competitors are named only in 1-star reviews.** One guest recommends Ameristar's truck parking. Another says the same slot machines pay bonuses at Harrah's and Bally's but not at Argosy.
- **Staff are named only in praise.** The one named employee, Mardeneli, appears in a 5-star review.
- NER needed real manual work: spaCy mistakes capitalized words and all-caps text for names, and misses lower-case names.

**How it can be applied.**
- Track **competitor mentions** as an early-warning signal of guests leaving for Ameristar or Harrah's.
- Use **named praise** to recognize employees.
- Keep the cleaning lists (exclusions, merges, relabels) as a maintained dictionary, so future reviews are processed the same way.

### 3.3 Sentiment analysis (Steps 12–16)

**What was done.**
- NLTK's VADER scored each written review: the negative, neutral and positive shares, plus a **compound** score from −1 to +1.
- The scores were added to the dataset and saved as `reviews_sentiment.csv`.

**Results.**

| | neg | neu | pos | compound |
|---|---|---|---|---|
| Mean | 0.09 | 0.67 | 0.24 | **0.21** |
| Median | 0.04 | 0.70 | 0.16 | **0.42** |
| Min | 0.00 | 0.00 | 0.00 | −0.97 |
| Max | 0.75 | 1.00 | 1.00 | 0.96 |

- **43 reviews are positive** (compound above 0.05), **23 negative** and **7 neutral**.
- 33 reviews score above +0.5 and 13 below −0.5: the distribution has **two groups** with little in between, like the star ratings.

![Compound sentiment distribution](images/08_sentiment_compound.png)

**How the scores relate.**

| Pair | Correlation |
|---|---|
| Positive and neutral | −0.83 |
| Positive and negative | −0.41 |
| Compound and positive | +0.61 |
| Compound and negative | −0.61 |
| Compound and neutral | −0.28 |

- Neutral is the largest share in most reviews (60 of 73), because most words are ordinary descriptions (*room, slots, line*).
- 31 reviews contain both positive and negative words, such as *"the dining was great. However they charged me twice…"*.

![Positive vs neutral](images/09_positive_vs_neutral.png)

**What it means.**
- The written reviews lean positive on average, but the strongly negative ones are long and detailed.
- VADER misses insults and slang that are not in its word list: *"Scumbags"* scores as neutral.

**How it can be applied.**
- Use the compound score to **sort incoming reviews**, so the most negative are read and answered first.
- Use sentiment as a quick weekly indicator, alongside the star rating (see Section 4).

### 3.4 Topic modeling (Steps 17–23)

**What was done.**
- Removed English stopwords plus casino-specific filler words: *casino, argosy, place*, general praise such as *great* and *fun*, and filler verbs.
- Weighted the words with TF-IDF.
- Used LDA to group them into themes, separately for:
  - all 73 written reviews;
  - the 30% most negative reviews (21);
  - the 30% most positive reviews (21).

**Results: all reviews** (3 themes; with 2 the themes were mixed, and with 4 one theme could not be named).

| Theme | Top words | Reviews closest |
|---|---|---|
| Games, slots and the Vegas-style floor | games, slots, play, broke, free, tables, style, vegas | 27 |
| Complaints: parking, dirty rooms and staff | truck, parking, scumbags, room, machines, staff, dirty, buffet | 23 |
| The hotel stay, food and slot payouts | slots, pay, room, run, whole, order, food, hotel | 23 |

**Most negative reviews** (all 21 contain negative words)

| Theme | Top words | Example |
|---|---|---|
| Dirty rooms, and doubts about slot payouts | dirty, 90, doubt, says, rtp, rooms, highly, stay | *"sheets were nasty and dirty with hair"*; *"Slots RTP says 90% but I highly doubt it"* |
| Losing money, rude staff and no truck parking | machines, truck, parking, rude, cleaning, lost, poor, loss | *"the pay outs are horrible"* |
| Run-down, broken rooms and poor service | broke, slots, pay, food, room, nearby, run, service | *"Rooms really run down. Slots weren't nice. No food nearby."* |

**Most positive reviews**

| Theme | Top words | Example |
|---|---|---|
| Clean, friendly, attentive service | clean, free, open, buffet, attentive, yay, times, friendly | *"Clean, nice selection of games."* |
| A relaxed, Vegas-style escape | broke, vegas, style, grind, escape, location, machines, decent | *"Decent location. Good draught beer. Nice staff and good selection of machines."* |
| Winning, or enjoying the game anyway | games, winning, spot, win, lose, attitude, might, plays | *"win or lose but it's all for fun have a good attitude"* |

**What it means.**
- **Unhappy guests talk mostly about the hotel rooms**: two of the three negative themes are about rooms that are dirty, broken or run down.
- **Staff and cleanliness appear on both sides.** "Rude" and "dirty" lead the complaints; "attentive", "friendly" and "clean" lead the praise. These topics decide whether a visit is good or bad.
- Slots also appear on both sides: guests enjoy the machines but complain when they don't pay out.

**How it can be applied.**
- Put **housekeeping and staff courtesy** first. They drive the worst reviews, are under management's control (unlike slot luck), and guests praise them when they are done well.
- Use the themes as a **fixed list of topics** to tag every new review, so the share of complaints about each topic can be tracked over time.

### 3.5 Text summarization (Steps 24–30)

**What was done.**
- Selected the **10 longest highest-rated reviews (4–5 stars)** and the **10 longest lowest-rated reviews (1 star)**. 4-star reviews were included because most 5-star reviews are too short to summarize.
- Summarized each review two ways:
  - **TextRank** (pytextrank): extractive, it copies the most important sentences;
  - **Pegasus** (`google/pegasus-xsum`, on a T4 GPU): abstractive, it writes a new sentence.
- Tuned the lengths: TextRank keeps 1 sentence for reviews under 60 words and 2 for longer ones, and Pegasus's maximum length follows each TextRank summary.

**Results: length.**

| Group | Review words | TextRank words | Pegasus words | Pegasus ÷ TextRank |
|---|---|---|---|---|
| Highest (4–5 stars) | 38 | 18 | 15 | 0.83 |
| Lowest (1 star) | 129 | 44 | 27 | 0.61 |

**Results: quality of the 20 Pegasus summaries.**

| Result | Summaries | Example |
|---|---|---|
| Faithful to the review | 7 | *"We stayed at this hotel for a week and it is a disgrace..it is dirty and gone downhill."* |
| Invents a place or source | 8 | A cancelled New Year's Eve booking became a hotel *"in Belfast, Northern Ireland"* |
| Changes the meaning | 2 | A review recommending Ameristar became *"Ameristar… one of the worst places"* |
| Stops mid-sentence | 3 | *"This is my first time playing at a casino and"* |

**Examples side by side.**

| Review (1 star) | TextRank | Pegasus |
|---|---|---|
| A guest compares the same machines at other casinos (170 words) | *"I play these same machines at Harrahs and Ballys and I've never went through so much money and so many spins without a bonus. Well I counted 289 spins and never got one single bonus and I ran out of money."* | *"The Argosy Hotel and Casino in Atlantic City, New Jersey is closing its doors for a few months while they remodel the building."* |
| A dirty-room complaint (92 words) | *"The hair and grime on ledge of shower, around toilet was black, and hair on the floor. Ice machine was broke and told we needed to go to first floor and we were on the 9th."* | *"We stayed at this hotel for a week and it is a disgrace..it is dirty and gone downhill."* |

**What it means.**
- The lowest-rated reviews are more than three times longer than the highest-rated ones (129 vs. 38 words): unhappy guests explain in detail. Summarization is most useful on complaints.
- **TextRank is reliable**: it only uses the guest's own words, so it never changes the meaning. Its two sentences usually state the main complaint.
- **Pegasus reads smoothly but is not reliable here.** It was trained on news, so it expects a story about a named place and invents one.
- Setting up Pegasus took a GPU, an extra library (`sentencepiece`) and a 2.3 GB download. The model loaded in 60 seconds and wrote the 20 summaries in 31 seconds.

**How it can be applied.**
- Use **TextRank** to produce a short daily digest of new complaints for managers.
- Do not use an abstractive model like Pegasus for reporting complaints unless every summary is checked against the original.

### 3.6 Retrieval-augmented generation (RAG) (Steps 32–41)

**What was done.** Built a question-answering tool over the reviews:
- each review is turned into an **embedding** that captures its meaning (`all-MiniLM-L6-v2`);
- for a question, the 5 closest reviews are retrieved;
- a small language model (**Qwen2.5-3B-Instruct**) answers using only those reviews, citing them by number.

**Results.**

| Test | Result |
|---|---|
| Asking the AI *without* the reviews | It placed Argosy on the Mississippi in St. Louis: the wrong city |
| Embeddings: "The slots never pay out" vs. "I lost all my money on the machines" | Closeness 0.34, with no words in common; "The dealer was friendly" scores 0.08 |
| General question about the casino | The search matched short reviews like "Pretty casino". No review names "Argosy Riverside", so the AI said the reviews don't say |
| "Complaints about the casino hosts and comps?" | **Most useful.** It found the high-limit player refused a one-night room comp |
| "What do customers say about the hotel rooms?" | 2 of 5 claims fully supported. One quote had the wrong review number, a billing complaint was called a room complaint, and it concluded guests "generally like the rooms" |
| "What do happy customers mention most?" | Least useful. The search pulled in 1-star reviews and the AI pasted text instead of summarizing |
| "How many customers complain about dirty hotel rooms?" | Reading 5 reviews: 3 (all correct). Reading 30 reviews: 4 (2 of them wrong). **Real answer: 5** |

**What it means.**
- RAG answers specific "what do guests say about…" questions in seconds, with citations anyone can check, and it does not invent facts the way the AI did without the reviews.
- It makes small, believable errors, and it **cannot count**. Reading more reviews made the count worse.

**How it can be applied.**
- A "chat with our reviews" tool for managers is useful as **a first look**, provided:
  - every answer shows its cited reviews;
  - someone opens them before acting;
  - "how many" questions go to code and dashboards, not to the AI.

---

## 4. Text analytics together with numerical analysis

The most useful results came from combining text analytics with the **numerical, non-text data** in each review: the star rating and the date.

### Example 1: VADER sentiment vs. star rating (Step 15)

| Stars | Reviews | Average compound sentiment | Median |
|---|---|---|---|
| 1 | 27 | −0.16 | −0.15 |
| 2 | 5 | −0.13 | −0.11 |
| 3 | 9 | −0.06 | 0.00 |
| 4 | 10 | +0.59 | +0.60 |
| 5 | 22 | +0.67 | +0.67 |

**Spearman correlation between stars and sentiment: 0.59.**

![Sentiment by star rating](images/10_sentiment_by_rating.png)

- The text and the stars **agree on direction**: 4- and 5-star reviews are clearly positive, and no 4- or 5-star review has negative text.
- They **disagree in instructive ways**. 1-, 2- and 3-star reviews all look about the same to VADER, and **7 of the 27 one-star reviews read as positive**. Guests are polite before complaining (*"the dining was great. However…"*), praise a competitor, or use casino words like *win* and *bonus*.

### Example 2: entity categories vs. star rating (Step 10)

| Reviews that mention… | Reviews | Average stars |
|---|---|---|
| A competitor | 2 | **1.00** |
| A place | 4 | 1.00 |
| An organization, product or event | 4 | 1.50 |
| Argosy, Penn or PENN Play | 5 | 1.60 |
| An Argosy venue (Bonus Desk, Hoos House, HOPS) | 3 | 1.67 |
| A date or time | 15 | 1.80 |
| A number or amount | 19 | 2.11 |
| A person (staff) | 1 | **5.00** |
| *All written reviews* | *73* | *2.93* |

- Guests who name a competitor, a place or the company itself are among the least satisfied.
- Guests who name a staff member are delighted.

### Example 3: written vs. star-only reviews (Steps 3 and 15)

Written reviews average **2.93 stars**, star-only reviews **4.45**.

### What combining the two gives Argosy

1. **The stars say how much; the text says why.** A 1-star rating alone tells management only that a guest was unhappy. The text, through entities, topics and summaries, tells it *what* to fix: a dirty shower, a refused comp, a missing truck lot.
2. **Disagreements are worth reading.** A 1-star review with positive text is usually a guest who liked part of the visit (the dining) but was failed on one specific thing (billing). That is the most fixable kind of complaint.
3. **Each signal checks the other.** Sentiment can be computed for every review instantly, and the stars confirm it is measuring the right thing (0.59). The stars alone would miss that the 5-star group is mostly silent and the text comes mostly from unhappy guests.
4. **Ratings over time plus topics.** Combining review dates and ratings with the topic of each review lets the business see *which* problem is growing, not only that the rating is moving. The 2026 reviews so far average about 3.4 stars, against 3.6 in 2022; the samples are small, but tagging each review's topic would show what is behind that drift.
5. **Priorities backed by both.** Competitor mentions are rare (2 reviews) but always come with 1 star, and staff names are rare but always with 5 stars. Without the ratings, these small groups would look unimportant.

---

## 5. Conclusion: operational steps for the business

The reviews tell a consistent story across all six methods:
- the hotel rooms and staff courtesy drive Argosy Riverside's worst reviews;
- cleanliness and attentive staff drive its best;
- billing errors, slot payouts and thin floor service follow.

These are the operational steps, in order of priority:

| # | Step | What to do | Owner | Track in the reviews |
|---|---|---|---|---|
| 1 | **Fix housekeeping** | Inspect every room before check-in; treat broken ice machines, drawers and ports as maintenance tickets with a repair deadline; remove used linen from hallways the same day | Hotel operations | Mentions of dirty or broken rooms per quarter (5 guests today) |
| 2 | **Train staff on courtesy** | Guest-service training for the front desk, the Bonus Desk and the casino hosts; recognize staff that guests name in praise | Guest services, HR | Reviews mentioning rude staff; staff named in praise |
| 3 | **Make comps predictable** | Write and publish comp guidelines by PENN Play tier, so a high-limit player is not surprised by a refusal | Casino marketing, hosts | Comp complaints |
| 4 | **Audit reservations and billing** | Check the online booking flow for cancelled and double-charged stays; give one guest-relations owner every dispute, with a fixed response time | Hotel front office, finance | Billing and booking complaints |
| 5 | **Strengthen floor service** | Staff cocktail service and open tables for peak nights, such as Friday; communicate slot promotions and payout information clearly; review the truck parking policy or point drivers to nearby truck parking | Casino operations | Wait-time, payout and parking complaints |
| 6 | **Close the feedback loop** | Reply publicly to every review; invite satisfied guests to write one (for example, a QR code at the cage and at checkout), so the text stops over-representing complaints | Marketing | Share of 4–5 star reviews with text |
| 7 | **Monitor continuously** | Run this notebook as a weekly pipeline (below) and review the dashboard in the weekly operations meeting | Business analytics | All of the above, weekly |

### Continuous monitoring with text analytics

1. **Collect** new Google reviews weekly with SerpApi, and later add TripAdvisor, hotel survey comments and front-desk complaint logs.
2. **Store** them in one table keyed by `review_id`, so no review is counted twice, with the raw text unchanged, the reviewer's personal details removed, and the API key in a secrets manager rather than in the code.
3. **Analyze** each new review automatically with the notebook's steps:
   - VADER sentiment;
   - entities, using the maintained exclusion and merge lists;
   - a topic tag from a fixed list (rooms, staff, comps, billing, slots, food and drink, parking);
   - a TextRank summary.
4. **Monitor** a weekly dashboard of stars, sentiment and topics, with alerts, for example two or more dirty-room reviews in one week sent to the housekeeping manager.
5. **Act and check.** Managers read the cited reviews before acting. Counts always come from code, never from the language model. Every quarter, check that sentiment still tracks the stars (baseline Spearman 0.59) and update the word lists.

**Limitations.**
- The dataset is small (73 written reviews), and the written reviews over-represent unhappy guests.
- The results show clear, repeated patterns, not exact proportions.
- They should be combined with the casino's internal data (complaint logs, surveys, room inspections) before large investments are made.

---

## 6. Repository and how to run it

| Path | Contents |
|---|---|
| `README.md` | This report |
| `notebook/CIS617_Argosy_Review_Analytics.ipynb` | The full Colab notebook, Steps 1–41, with all outputs and written findings |
| `images/` | The charts used in this report, exported from the notebook's outputs |

**To run the notebook:**
1. Open it in Google Colab.
2. In Step 1, set `path` to a folder in your Google Drive.
3. In Step 2, replace `YOUR_SERPAPI_KEY` with your own SerpApi key.
4. Run the cells in order. For Units 6 and 7, switch to a GPU first: *Runtime ▸ Change runtime type ▸ T4 GPU*. The first run downloads the Pegasus model (about 2.3 GB) and the Qwen model (about 6 GB).

The notebook saves `reviews.csv`, `name_entities.csv`, `reviews_sentiment.csv` and `review_summaries.csv` to your Drive folder. They are not stored in this repository because the raw download includes reviewers' public profile details.

**Tools:** Python, pandas, matplotlib, seaborn, SerpApi, spaCy and displacy, pytextrank, NLTK (VADER, stopwords), scikit-learn (TF-IDF, LDA), Hugging Face transformers (Pegasus, Qwen2.5-3B-Instruct) and sentence-transformers (all-MiniLM-L6-v2).

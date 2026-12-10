# What Drives Positive and Negative Yelp Reviews?

INST 425: AI for Text Analysis, Fall 2026. Chenhao Wu and Hein Linn Htet.

We apply topic modeling to medium-to-long Yelp reviews to find the themes behind positive and negative reviews, compare how wording differs within themes both sides share, and test whether longer reviews give more specific, actionable feedback.

## What's in this repository

- `INST425_Yelp_Topic_Analysis_Hein_Htet_Chenhao_Wu_final.ipynb`: the full analysis, with all outputs saved.

## Data

[Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) (Zhang et al., 2015), loaded inside the notebook with `load_dataset("Yelp/yelp_review_full", split="train")`. Nothing needs to be downloaded by hand.

## How to run

1. Open the notebook in Google Colab (File → Open notebook → GitHub, then paste this repository's URL) or in Jupyter with Python 3.
2. Run all cells from top to bottom. The first code cell installs `datasets`, `tomotopy` and `bertopic`.
3. A GPU speeds up the BERTopic embedding step but is not required; on a CPU the run takes longer.
4. Tables, figures and example reviews are saved to an `outputs/` folder.

A fixed random seed (42) is used throughout, and the setup section prints the package versions used.

## Methods in brief

- **Labels:** 1–2 stars are negative, 4–5 positive, and 3-star reviews are dropped. Reviews of 100+ words are kept, sampled to 25,000 per sentiment.
- **Topic models:** BERTopic (all-MiniLM-L6-v2 embeddings, UMAP, HDBSCAN) as the main model and LDA (tomotopy, k = 20) as a baseline, each fit on both sentiments together.
- **RQ1:** the share of positive reviews in each topic, against a 50% baseline.
- **RQ2:** Fightin' Words comparisons within the four topics closest to 50% positive.
- **RQ3:** topic breadth, concrete details and suggestion phrases across five length bins, on a separate sample of 10,000 reviews of all lengths.
- **Supporting classifier:** logistic regression on TF-IDF unigrams and bigrams.

## Note

The notebook includes cells for a word intrusion test and a manual review of example reviews. These were not completed and are listed as future work in the paper.

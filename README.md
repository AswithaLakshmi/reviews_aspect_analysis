# Amazon Reviews Sentiment & Aspect-Based Product Intelligence
An NLP and machine-learning project that analyzes Amazon product
reviews, classifies review sentiment, extracts product-related aspects,
and generates product-level insights such as strengths, weaknesses, and
an overall sentiment-based recommendation.
Project Overview
Customer reviews contain useful feedback, but reading large numbers of
reviews manually is time-consuming. This project explores how NLP can
turn review text into structured insights.

The current notebook workflow includes:
1. Loading and exploring Amazon review data.
2. Sampling and cleaning review records.
3. Converting star ratings into three sentiment labels.
4. Preprocessing review text.
5. Training TF-IDF-based sentiment classifiers.
6. Extracting noun-phrase candidates with spaCy and filtering them into
   product aspects.
7. Assigning sentiment to aspect contexts using the trained sentiment
   classifier.
8. Aggregating aspect sentiment by product.
9. Generating product reports with strengths, weaknesses, evidence
   counts, and recommendations.
Dataset
The notebook reads a local CSV file named reviews.csv.

The source file loaded by the notebook contains 568,454 rows and 10
columns. The notebook then takes a reproducible random sample of
50,000 rows (random_state=42). After dropping missing records and
duplicate review text, the working sample contains 46,317 rows.

Relevant columns include:

  Column        Description
  ProductId   Product identifier
Score       Star rating (1--5)
Summary     Review title/summary
Text        Review text

The sentiment labels are derived from star ratings:

  Star rating   Sentiment
  1--2          Negative
3             Neutral
4--5          Positive

These are rating-derived labels, not independently human-annotated
sentiment labels.
Current scope: The notebook's spaCy aspect extraction is run on
the first 10,000 rows of the cleaned sample. Product-level reports are
therefore based on the aspect observations generated from that subset,
not all 46,317 cleaned reviews.

Tech Stack
- Python
- Pandas and NumPy
- NLTK
- spaCy (en_core_web_sm)
- scikit-learn
- TF-IDF
- Logistic Regression
- Linear Support Vector Classification (LinearSVC)
- Matplotlib and Seaborn
Workflow
1. Data preparation
- Load reviews.csv.
- Take a random sample of 50,000 records.
- Remove missing rows.
- Remove duplicate review text.
- Explore rating and sentiment distributions.
2. Sentiment labeling
Ratings are mapped to Positive, Neutral, and Negative classes using the
rule described above. The class distribution is imbalanced, with
Positive reviews forming the majority class.
3. Text preprocessing
The notebook performs:
- Lowercasing
- HTML-tag and URL removal
- Punctuation and extra-whitespace cleanup
- NLTK word tokenization
- Stopword removal while retaining negation words such as not, no,
  and never
- WordNet lemmatization with POS tagging
4. Sentiment classification
The processed text is split into training and test sets using an 80:20
stratified split (random_state=42).

Text features are generated using TfidfVectorizer with:
- max_features=10000
- ngram_range=(1, 2)
- min_df=2
The notebook experiments with:
- Logistic Regression
- Balanced Linear SVM (LinearSVC(class_weight="balanced"))
Evaluation includes accuracy, precision, recall, F1-score,
classification reports, and confusion matrices.
5. Aspect extraction and sentiment
spaCy's en_core_web_sm pipeline is used to identify noun chunks as
aspect candidates. The notebook cleans and filters these candidates
using a keyword list covering aspects such as:
- Taste and flavor
- Price and value
- Quality
- Texture
- Packaging
- Ingredients
- Freshness
- Smell and aroma
- Size and quantity
- Appearance
Aspect context is then classified using the trained Linear SVM sentiment
model.

Method note: This is a noun-chunk/keyword-filtering approach with
classifier-based aspect-context sentiment. It is not a separately
fine-tuned aspect extraction model. Aspect extraction and aspect
sentiment should be validated on manually reviewed examples, especially
for sentences containing multiple aspects with different sentiments.
6. Product-level insights
Aspect sentiment observations are grouped by ProductId and aspect. The
notebook calculates:
- Positive, Negative, and Neutral observation counts
- Percentage distribution by sentiment
- Aspect sentiment score: (Positive - Negative) / Total
- Evidence level based on the number of aspect observations
- Weighted and overall product scores
- A confidence-adjusted ranking score
- Product strengths and weaknesses
- A text-based recommendation
The report's evidence count refers to aspect observations, not
necessarily unique reviews.
Results recorded in the notebook
The notebook's existing classification reports show:

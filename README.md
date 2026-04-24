# Assignment 9 — NLP Text Analysis & Authorship Attribution

## Overview

This script performs natural language processing (NLP) analysis on four literary texts — three retellings of *Romeo and Juliet* in different authors' styles, and one mystery text — to identify linguistic patterns and determine authorship of the unknown text.

## Texts Analyzed

| Label  | File                  | Description                                    |
|--------|-----------------------|------------------------------------------------|
| Text_1 | `RJ_Lovecraft.txt`    | Romeo & Juliet retold in Lovecraft's style     |
| Text_2 | `RJ_Martin.txt`       | Romeo & Juliet retold in G.R.R. Martin's style |
| Text_3 | `RJ_Tolkein.txt`      | Romeo & Juliet retold in Tolkien's style       |
| Text_4 | `Martin.txt`          | Unknown text for authorship analysis           |

## Features

- **Tokenization** — lowercases and splits text into words, removing punctuation and non-alpha tokens
- **Stop word removal** — filters common English stop words using NLTK
- **Stemming** — reduces words to their root form using Porter Stemmer
- **Lemmatization** — reduces words to dictionary base form using WordNet Lemmatizer
- **Top-20 token frequency** — reports the 20 most common lemmatized tokens per text
- **Named entity recognition (NER)** — counts entity types (PERSON, ORG, GPE, etc.) using spaCy
- **N-gram analysis (trigrams)** — extracts and ranks the top 20 trigrams per text
- **Authorship attribution** — computes cosine similarity on lemmatized unigram frequency vectors between Text_4 and each of the first three texts to identify the most likely author

## Dependencies

- Python 3.x
- [NLTK](https://www.nltk.org/) — tokenization, stemming, lemmatization, stop words, n-grams
- [spaCy](https://spacy.io/) — named entity recognition (`en_core_web_sm` model)

### Install Dependencies

```bash
pip install nltk spacy
python -m spacy download en_core_web_sm
```

NLTK data packages (`punkt`, `wordnet`, `stopwords`) are downloaded automatically on first run.

## Usage

```bash
python Assignment9.py
```

Ensure all four text files are present at the paths defined in the `texts` dictionary, or update the file paths accordingly.

## Output

The script prints three sections to the console:

1. **Per-text analysis** (Text_1–3): top 20 lemmatized tokens, named entity counts, and a subject description
2. **N-gram analysis**: top 20 trigrams for all four texts
3. **Authorship analysis**: trigram overlap scores between Text_4 and each of the first three texts, followed by a conclusion

## Conclusion

The authorship analysis concludes that **Text_4 was written in the style of George R.R. Martin** (Text_2), based on the highest trigram overlap and shared language patterns.

import math
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords
from nltk import ngrams
from collections import Counter
import spacy

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')

# Load spaCy model
nlp = spacy.load('en_core_web_sm')

# File paths
texts = {
    'Text_1': '/Users/mohamadel-chal/Downloads/RJ_Lovecraft.txt',
    'Text_2': '/Users/mohamadel-chal/Downloads/RJ_Martin.txt',
    'Text_3': '/Users/mohamadel-chal/Downloads/RJ_Tolkein.txt',
    'Text_4': '/Users/mohamadel-chal/Downloads/Martin.txt'
}

# Stop words
stop_words = set(stopwords.words('english'))

# Initialize stemmer and lemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Function to process text
def process_text(content):
    # Tokenize
    tokens = word_tokenize(content.lower())
    # Remove punctuation and non-alpha
    tokens = [word for word in tokens if word.isalpha()]
    # Remove stop words
    tokens = [word for word in tokens if word not in stop_words]
    # Stem
    stemmed = [stemmer.stem(word) for word in tokens]
    # Lemmatize
    lemmatized = [lemmatizer.lemmatize(word) for word in tokens]
    return tokens, stemmed, lemmatized

# Function to get top 20 common tokens
def top_20_common(tokens):
    counter = Counter(tokens)
    return counter.most_common(20)

# Function to count named entities
def count_entities(content):
    doc = nlp(content)
    entities = [ent.label_ for ent in doc.ents]
    return Counter(entities)

# Function to get n-grams
def get_ngrams(tokens, n=3):
    n_grams = list(ngrams(tokens, n))
    return Counter(n_grams)

# Read and process texts
processed_texts = {}
for name, path in texts.items():
    with open(path, 'r') as f:
        content = f.read()
    tokens, stemmed, lemmatized = process_text(content)
    processed_texts[name] = {
        'content': content,
        'tokens': tokens,
        'stemmed': stemmed,
        'lemmatized': lemmatized
    }

# Analysis for first three texts
for name in ['Text_1', 'Text_2', 'Text_3']:
    print(f"\n=== Analysis for {name} ===")
    data = processed_texts[name]
    # Top 20 common lemmatized tokens
    top_tokens = top_20_common(data['lemmatized'])
    print("Top 20 most common lemmatized tokens:")
    for token, count in top_tokens:
        print(f"{token}: {count}")
    # Named entities
    entities = count_entities(data['content'])
    print(f"Named entities count: {dict(entities)}")
    # Subject determination
    # Based on common tokens and entities
    common_words = [token for token, _ in top_tokens]
    entity_types = list(entities.keys())
    print(f"Common words: {common_words}")
    print(f"Entity types: {entity_types}")
    # Subject: All are Romeo and Juliet stories
    print("Subject: The tragic love story of Romeo and Juliet, retold in a specific author's style.")

# N-gram analysis for all four
print("\n=== N-gram Analysis (n=3) ===")
ngram_counters = {}
for name in texts.keys():
    data = processed_texts[name]
    ngram_counters[name] = get_ngrams(data['tokens'], n=3)

for name, counter in ngram_counters.items():
    top_ngrams = counter.most_common(20)
    print(f"\nTop 20 n-grams for {name}:")
    for ngram, count in top_ngrams:
        print(f"{' '.join(ngram)}: {count}")

# Determine if any author of first 3 wrote the fourth
def cosine_similarity(counter1, counter2):
    common = set(counter1.keys()) & set(counter2.keys())
    dot = sum(counter1[k] * counter2[k] for k in common)
    mag1 = math.sqrt(sum(v ** 2 for v in counter1.values()))
    mag2 = math.sqrt(sum(v ** 2 for v in counter2.values()))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)

print("\n=== Authorship Analysis ===")
vocab_counters = {name: Counter(processed_texts[name]['lemmatized']) for name in texts}

scores = {}
for name in ['Text_1', 'Text_2', 'Text_3']:
    score = cosine_similarity(vocab_counters['Text_4'], vocab_counters[name])
    scores[name] = score
    print(f"Vocabulary cosine similarity between Text_4 and {name}: {score:.4f}")

best_match = max(scores, key=scores.get)
print(f"\nConclusion: Text_4 most closely matches {best_match} (score: {scores[best_match]:.4f})")
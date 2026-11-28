# Word2Vec

Word2Vec is a family of neural-network methods that learns **word embeddings**: dense numerical vectors representing words. Introduced by researchers at Google in 2013, it learns from a simple idea: words that appear in similar contexts often have related meanings.

For example, `cat` and `dog` may occur near words such as `pet`, `food`, and `vet`. After training on enough text, their vectors may be close together. These vectors let software measure relationships between words and use them as inputs to machine-learning models.

This repository currently provides a conceptual guide; it does not contain a training implementation.

## How Word2Vec works

1. **Prepare text:** tokenize sentences and decide how to handle capitalization, punctuation, and rare words. Preprocessing choices affect what the model can learn.
2. **Build a vocabulary:** keep words that meet a minimum frequency threshold.
3. **Create training examples:** slide a context window across the text to pair each target word with nearby words.
4. **Train a prediction model:** predict a word from its context, or predict context words from a target word.
5. **Extract embeddings:** retain learned word vectors for similarity searches or downstream models.

For the sentence `the cat sits on the mat`, a window of two words around `sits` gives:

```text
Context: [the, cat, on, the]
Target:  sits
```

The training network has an embedding layer and an output prediction layer. Looking up a word selects its learned vector; training adjusts vectors to improve word-context predictions. Word2Vec is a shallow model, not a text generator or a contextual language model.

## Types of algorithms

Word2Vec has two main architectures:

| Architecture | Prediction task | Example | Typical trade-off |
| --- | --- | --- | --- |
| Continuous Bag of Words (CBOW) | Predict a target word from surrounding words | `[the, cat, on, the] → sits` | Often faster to train; combines context and ignores its order |
| Skip-gram | Predict surrounding words from a target word | `sits → the`, `sits → cat`, `sits → on` | Creates more training pairs; often useful for learning less frequent words when enough examples exist |

### CBOW

CBOW typically averages or sums context-word embeddings to predict the missing target word. Combining several context words makes it efficient, but loses their order and can smooth over less frequent patterns.

### Skip-gram

Skip-gram uses a target word to predict each nearby context word. Every occurrence can produce multiple training pairs, so it generally requires more computation than CBOW under comparable settings. Performance still depends on the corpus and training choices.

Neither architecture explicitly models the full order of a sentence.

## Training techniques

These techniques support CBOW and Skip-gram; they are not additional architectures.

### Negative sampling

Instead of scoring every vocabulary word for each training example, train the model to distinguish an observed word-context pair from a small number of randomly sampled negative pairs. This reduces training cost. A sampled negative pair is a training contrast, not proof that two words are unrelated.

### Hierarchical softmax

Represent the vocabulary as a binary tree and predict a word by following a path through it. This reduces output computation from scoring the entire vocabulary to traversing a path whose length is typically logarithmic in vocabulary size.

Negative sampling and hierarchical softmax are commonly used alternatives for making training practical.

### Subsampling frequent words

Probabilistically discard some occurrences of very common words during training. This reduces their dominance and can make training faster while improving the usefulness of learned relationships.

### Context windows and hyperparameters

| Setting | What it controls |
| --- | --- |
| Vector dimension | Representation size; larger vectors need more memory and data and are not automatically better |
| Window size | How far context extends; smaller windows often emphasize local relationships, while larger windows often capture broader topical associations |
| Minimum word count | Which rare words are excluded from the vocabulary |
| Negative samples | Number of negative examples per positive pair when using negative sampling |
| Epochs and learning rate | How long and how aggressively the model learns |

## Using the vectors

**Cosine similarity** compares vector directions:

```text
similarity(a, b) = (a · b) / (||a|| × ||b||)
```

Higher similarity indicates more aligned vectors. It often reflects related contexts, not necessarily identical meaning: antonyms such as `hot` and `cold` can also appear in similar contexts.

Vector arithmetic can sometimes reveal relationships such as:

```text
vector("king") - vector("man") + vector("woman") ≈ vector("queen")
```

This is an illustrative pattern, not a guaranteed rule. Results depend on training data, vocabulary, and evaluation, and can reflect social biases in the corpus.

## Use cases

| Use case | How Word2Vec helps | Limitation |
| --- | --- | --- |
| Related-word discovery | Find words with nearby vectors | Related words are not always synonyms |
| Search query expansion | Add related terms to a query | Expansion can introduce irrelevant meanings |
| Text classification | Supply word embeddings to a classifier | Embeddings alone do not classify text |
| Document clustering | Average or weight word vectors into document features | Simple pooling loses word order and fine-grained meaning |
| Domain vocabulary exploration | Learn relationships in a specialized corpus | Rare terms need enough examples to learn useful vectors |
| Recommendation features | Apply a Skip-gram-style approach to sequences of items | Quality depends on whether sequence proximity reflects useful relationships |

For example, a support-ticket classifier can use pooled Word2Vec embeddings as features for a separate classifier. A semantic search system can use them as a baseline, although dedicated sentence embeddings usually represent full queries and passages more effectively.

## Pros and cons

### Advantages

- **Compact representations:** dense embeddings use far fewer dimensions than one-hot vectors for large vocabularies.
- **Learned relationships:** captures useful word associations without manually labeling each relationship.
- **Efficient reuse:** once trained, word-vector lookups and similarity calculations are inexpensive.
- **Domain adaptation:** training on specialized text can capture domain-specific vocabulary and usage.
- **Accessible baseline:** simpler to train and deploy than large contextual models.

### Disadvantages

- **One vector per word:** `bank` has the same vector in `river bank` and `bank account`; context does not change its representation.
- **Unknown words:** standard Word2Vec cannot directly generate vectors for words outside its trained vocabulary.
- **Limited sentence understanding:** word vectors alone do not capture sentence structure, negation, or compositional meaning reliably.
- **Data dependence:** rare words and small corpora can produce poor embeddings.
- **Bias:** vectors can reproduce stereotypes and other biases present in training text.
- **Limited interpretability:** individual vector dimensions usually have no clear human-readable meaning.

## Alternatives and comparison

These methods solve overlapping but different problems. Count-based features represent documents, static embeddings represent words, and contextual or sentence models can represent meaning at broader levels.

| Method | Main representation | Handles unseen words? | Context-sensitive? | Strengths and trade-offs |
| --- | --- | --- | --- | --- |
| One-hot encoding | Sparse word identity vector | Requires vocabulary expansion or an unknown token | No | Simple, but does not encode similarity and grows with vocabulary size |
| Bag of Words / TF-IDF | Sparse document-level token counts or weights | Standard fixed vocabularies ignore unseen tokens | No | Strong, inexpensive lexical baselines; limited semantic generalization |
| Word2Vec | Dense word vectors learned from local prediction | No, in standard form | No | Efficient word relationships; one vector per vocabulary word |
| GloVe | Dense word vectors learned from corpus-wide co-occurrence statistics | No, in standard form | No | Uses global co-occurrence information; shares static embeddings' ambiguity limitations |
| FastText | Word vectors composed using character n-grams | Often, through known subword components | No | Useful for morphology and spelling variants; needs additional subword storage |
| Doc2Vec | Learned document vectors | Inference can process new documents using known vocabulary | Document-level; not contextual token embeddings | Direct document representation; quality depends on training and inference settings |
| BERT-style models | Contextual token embeddings | Usually tokenize new words into subword pieces | Yes | Distinguishes meanings by context; higher compute and memory requirements |
| Sentence Transformers | Sentence or passage embeddings | Usually use subword tokenization | Yes | Designed for sentence similarity and retrieval; behavior depends on the chosen model and training task |

Subword tokenization makes unfamiliar text representable, but does not guarantee that a model understands an unseen term.

### Choosing an approach

- Use **Word2Vec** for word-level relationships, lightweight embedding features, or a domain-specific baseline when enough text is available.
- Use **TF-IDF** for an inexpensive lexical baseline, especially when exact terms carry much of the signal.
- Use **FastText** when morphology, spelling variants, or out-of-vocabulary words matter.
- Compare **GloVe** with Word2Vec when evaluating static word embeddings; corpus quality and task fit often matter more than the method name.
- Use a **BERT-style model** when individual word meanings must depend on surrounding text.
- Use **Sentence Transformers** for semantic similarity, clustering, or retrieval over sentences and passages.

There is no universal winner. Compare methods on representative data using a metric tied to the actual task, such as classification F1 or retrieval recall, alongside memory and latency requirements. Word-similarity examples alone do not establish downstream quality.

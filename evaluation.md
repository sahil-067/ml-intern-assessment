# Evaluation

## Trigram Model Design Choices

### Data Structure
I used a nested dictionary `self.counts[w1][w2][w3]` to store the counts of trigrams. This allows for efficient lookups of the next word given the previous two words.
- `self.counts`: Stores the count of `w3` following `w1` and `w2`.
- `self.total_counts`: Stores the total count of bigrams `(w1, w2)` appearing in the text, which is used for calculating probabilities.

### Text Cleaning and Tokenization
- **Cleaning**: I converted the text to lowercase and removed non-alphanumeric characters (except spaces) using regex. It simplifies the vocabulary and ensures that "Word" and "word" are the same.
- **Tokenization**: I used simple splitting with whitespace. This is sufficient for a basic N-gram model but could be improved with a better tokenizer (e.g., handling contractions).
- **Padding**: I added two `<START>` tokens at the beginning and one `<END>` token at the end of the text. This is standard for a trigram model to handle the start and end of sequences.

### Generation Strategy
- The generation starts with the context `['<START>', '<START>']`.
- At each step, the model looks at the last two words.
- It retrieves the counts of all possible next words.
- It calculates the probability distribution for these next words.
- It samples the next word using `random.choices` based on the probabilities.
- The process stops when `<END>` is generated or the maximum length is reached.

## Scaled Dot-Product Attention (Task 2)

I implemented the Scaled Dot-Product Attention mechanism using `numpy`.

### Implementation Details
- **Inputs**: Queries ($Q$), Keys ($K$), Values ($V$), and an optional mask.
- **Formula**: $\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
- **Steps**:
    1.  Compute attention scores by multiplying $Q$ and $K^T$.
    2.  Scale the scores by $\frac{1}{\sqrt{d_k}}$.
    3.  Apply the mask if provided (setting masked positions to a large negative number).
    4.  Apply softmax to obtain attention weights.
    5.  Multiply attention weights by $V$ to get the output.

### Demonstration
A demo script `src/attention/demo_attention.py` is provided. It generates random matrices for Q, K, and V and computes the attention output and weights. It also shows the effect of masking.

To run the demo:
```bash
python ml-assignment/src/attention/demo_attention.py
```

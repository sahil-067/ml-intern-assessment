import random
from collections import defaultdict, Counter
import re

class TrigramModel:
    def __init__(self):
        """
        Initializes the TrigramModel.
        """
        # Nested dictionary to store trigram counts: counts[w1][w2][w3] = count
        self.counts = defaultdict(lambda: defaultdict(Counter))
        self.total_counts = defaultdict(Counter)
        # total_counts[w1][w2] = total count of bigram (w1, w2) 

    def fit(self, text):
        """
        Trains the trigram model on the given text.

        Args:
            text (str): The text to train the model on.
        """
        # 1. Cleaning the text
        # Convert to lowercase
        text = text.lower()
        # Remove non-alphanumeric characters except spaces
        text = re.sub(r'[^a-z0-9\s]', '', text)
        
        # 2. Tokenizing the text into words
        words = text.split()
        
        # 3. Padding the text with start and end tokens
        # For trigram, we need 2 start tokens to predict the first word.
        tokens = ['<START>', '<START>'] + words + ['<END>']
        
        # 4. Counting the trigrams
        for i in range(len(tokens) - 2):
            w1 = tokens[i]
            w2 = tokens[i+1]
            w3 = tokens[i+2]
            
            self.counts[w1][w2][w3] += 1
            self.total_counts[w1][w2] += 1

    def generate(self, max_length=50):
        """
        Generates new text using the trained trigram model.

        Args:
            max_length (int): The maximum length of the generated text.

        Returns:
            str: The generated text.
        """
        # 1. Starting with the start tokens
        current_sequence = ['<START>', '<START>']
        generated_words = []
        
        for _ in range(max_length):
            w1 = current_sequence[-2]
            w2 = current_sequence[-1]
            
            # Get possible next words and their counts
            possible_next_words = self.counts[w1][w2]
            
            if not possible_next_words:
                break
                
            # 2. Probabilistically choosing the next word
            words = list(possible_next_words.keys())
            counts = list(possible_next_words.values())
            total = sum(counts)
            probabilities = [c / total for c in counts]
            
            next_word = random.choices(words, weights=probabilities, k=1)[0]
            
            if next_word == '<END>':
                break
                
            generated_words.append(next_word)
            current_sequence.append(next_word)
            
        return " ".join(generated_words)

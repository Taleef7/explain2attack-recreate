import pickle

with open('l2x_results/id_to_word.pkl', 'rb') as f:
    vocab = pickle.load(f)

print('Vocab size:', len(vocab))
print('Sample vocab entries:')
for i in range(min(10, len(vocab))):
    print(f'{i}: {vocab.get(i, "MISSING")}')

# Create word-to-id mapping
word_to_id = {v: k for k, v in vocab.items()}
print('\nReverse mapping sample:')
print('the:', word_to_id.get('the', 'NOT_FOUND'))
print('movie:', word_to_id.get('movie', 'NOT_FOUND'))
print('good:', word_to_id.get('good', 'NOT_FOUND'))

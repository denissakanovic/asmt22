# Next Word Predictor Using a Bigram Language Model
import pandas as pd
import string

dataset = f""
with open('dataset.txt', 'r') as f:
  for line in f:
    dataset = f"{dataset}{line}"

def parse_dataset(str: dataset):
  # create a vocabulary
  d = list(dataset)
  punc = ['"', ',', ';', "'", '!', '.', '--', '-', '---', '----']
  V = []
  #[T, h, i, s, ,]

  new_str = f""
  for i in range(len(d)  -1):
    if d[i] != ' ' and d[i] not in punc:
        new_str = f"{new_str}{d[i]}"
  #  elif d[i] in punc:
  #    new_str = f"{new_str}"
    elif d[i] in punc and d[i + 1] in list(string.ascii_lowercase):
        new_str = f"{new_str}{d[i + 1]}"
    else:
      if len(list(new_str)) > 0:
        V.append([new_str])
      new_str = f""
  
  # get all types
  not_unique = []
  unique = []

  for i in range(len(V)):
    for j in range(len(V) - 1):
      if V[i] == V[j + 1]:
        if V[i] not in not_unique and i != j+1:
          not_unique.append(V[i])


  for i in range(len(V) - 1):
    if V[i] not in not_unique and V[i] != ['s']:
      unique.append(V[i])
  
  unique_over_total = round(((len(unique) / (len(unique) + len(not_unique)))*100), 2)
  
  print('\n\n')
  #print(f'frequency: {unique_over_total}%')

  bi_tuple = []

  for i in range(len(V) - 1):
    bi_tuple.append(tuple([V[i][0], V[i + 1][0]]))
  
  
  # get unique tuples

  unique_bigrams = []

  for i in range(len(bi_tuple)):
    if bi_tuple[i] not in unique_bigrams:
      unique_bigrams.append(bi_tuple[i])

  print(bi_tuple)
  

  #print(f'total bi_tuple: {len(bi_tuple)}')
  #print(f'unique bi_tuple: {len(unique_bigrams)}')
  #print(f' unqiue {unique}')
  return V, unique, not_unique, unique_over_total, unique_bigrams, bi_tuple

from collections import defaultdict

def inner_dic():
  return defaultdict(int)

def sort_(tuple_):
  word, prob = tuple_
  return (-prob, word)

def mle_calculation(unique_bigrams):
  # P(wi | wi-1) = count(wi-1, wi) / count(wi-1)

  bigram_counts = defaultdict(inner_dic)
  total_counts = defaultdict(int)

  #converting a dic since we will have multiple words that are the same
  # we are doing this so that we can have one word "dataset" with a corresponding value to its # of occurrences in the corpus

  for w1, w2 in unique_bigrams:
    bigram_counts[w1][w2] += 1
    total_counts[w1] += 1   
  
  # conver the counts into probs
  probs = {}
  for w1 in bigram_counts:
    probs[w1] = {}
    total = total_counts[w1]
    for w2, c in bigram_counts[w1].items():
      probs[w1][w2] = round((c / total), 2) # P(w2|w1)

  print(f'MLE for Each Unique Bigram: {probs} \n\n')
  return probs, bigram_counts, total_counts

def k_words(inpW, probs, k=5):

  if inpW not in probs:
    print('Error.')
    return []
  
  data = list(probs[inpW].items())
  data.sort(key=sort_)
  return data[:k]

if __name__ == "__main__":

  V, unique, not_unique, unique_over_total, unique_bigrams, all_bigrams = parse_dataset(dataset)
  prob, bigram_counts, total_counts = mle_calculation(all_bigrams)

  for _ in range(3):
  
    inpW = input('Type A Single Word: ')
    five_words = k_words(inpW, prob, k=5)
    
    if len(five_words) < 5:
      print(f'We do not have five words to predict for you, we have {len(five_words)}')

    for w, p in five_words:
      print(f"User Input: {inpW} and Predicted Next Words -> {w}: {p:.4f}")

    print('\n')



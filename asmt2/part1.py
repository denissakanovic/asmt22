from Levenshtein import distance
import numpy as np
import string
#
#dataset = """This dataset contains the full text of Martin Luther King Jr.'s "I Have a Dream" speech, delivered on August 28, 1963. Known for its impact on the American civil rights movement and its vision of racial equality, the dataset includes the entire speech text and provides an analysis of word count with stop words, as well as text visualizations like bar graphs and word clouds. The dataset is used to understand the frequency and prominence of various words and phrases in the speech. Please note that I do not own the speech; it is owned by the King family and is provided here solely for educational and non-commercial purposes.
#"""

dataset = f""
with open('dataset.txt', 'r') as f:
  for line in f:
    dataset = f"{dataset}{line}"

def parse_dataset(str: dataset):
  # create a vocabulary
  d = list(dataset)
  punc = ['"', ',', ';', "'", '!']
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


  for i in range(len(V)):
    if V[i] not in not_unique and V[i] != ['s']:
      unique.append(V[i])
  
  unique_over_total = round(((len(unique) / (len(unique) + len(not_unique)))*100), 2)
  
  print('\n\n')
  #print(f'frequency: {unique_over_total}%')
  
  #print(f' unqiue {unique}')
  return V, unique, not_unique, unique_over_total

# word autocomplete / autocorrect
user_input =""
def autocorrect(dataset, user_input):
  # how does autocorrect work?
  # we will just go by the letters of the input and see what the closest one matches

  # user_input = Tiger
  
  user_l = [user_input]

  # get length of user_l
  # number of correct words
  count = 0 

  for i in range(len(dataset)):
    if dataset[i] == user_l:
      found = user_l
      return found
  
  return user_l

def find_levenshtein(V, user_input):
  # V = universal set
  calculations = {}

  for i in range(len(V)):
    c = distance(user_input, V[i][0])
    calculations[f"{V[i]}"] = c

  # find 5 best distances
  keys = list(calculations.keys())
  vals = list(calculations.values())
  # getting the index of where the keys should go based on their value
  # we sorting this dictionary by closest distance
  sort_val_idx = np.argsort(vals)

 # print(f'sort: {sort_val_idx}')
 # sorted_calc = {}
 # for i in sort_val_idx:
 #   print(f'{keys[i]}:{vals[i]}')
 #   sorted_calc[keys[i]] = vals[i]

  sorted_calculations = {keys[i]: vals[i] for i in sort_val_idx}

  #print(f'\nLevenshtein: {sorted_calculations}\n')

  print(f'\nTop 5 words with the smallest distance to "{user_input}":')
  count = 0
  for key, val in sorted_calculations.items():
    print(f'{key}:{val}')
    count += 1
    if count == 5:
      break
  

if __name__ == "__main__":
  vocab, unique, not_unique, W = parse_dataset(dataset)
  # has to be a word within the vocab
  user_input = input("Type Word: ")
  print('\n')

  # get the universe or N by adding the unique and not_unique
  N = (len(vocab))
  print(f'Total Number of Tokens: {N}')
  dataset_source = '"I Have a Dream" Speech by MLK"'

  f = autocorrect(vocab, user_input)
  count = 0

  if f not in unique and f not in not_unique:
    print(f)
    # just getting a universal set of all tokens

    print(f'Your word does not exist in: {dataset_source}. You will get the top 5 words with the smallest Levenshtein distance.')
    universal_set = unique.copy()
    for i in range(len(not_unique)):
      universal_set.append(not_unique[i])
    
    find_levenshtein(universal_set, f'{f[0]}')
    print('\n\n')
    # find 5 closest words to user input using levenshtein distance
  else:
    if f in unique:
      # we are doing 1 since it's unique and there is only 1 occurrence in the whole corpus
      prob = 1/N
      print(f'"{f[0]}" is a complete and correct word as per corpus:\n{dataset_source}\nand its probability is {round(((prob)*100), 2)}%')
    elif f in not_unique:
      # count(W)/N
      for i in range(len(vocab)):
        if f == vocab[i]:
          count += 1

      prob = count/N
      print(f'"{f[0]}" is a complete and correct word as per corpus:\n{dataset_source}\nand its probability is {round(((prob)*100), 2)}%')


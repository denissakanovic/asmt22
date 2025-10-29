import pandas as pd
import numpy as np

df = pd.read_csv('train.csv')
df.columns = df.columns.str.strip() # strip whitespaces and get hte columns of dataframe (text, label)
df['label'] = df['label'].str.strip().str.lower()
# label = line # and the class (positive, negative)

counts = df['label'].value_counts() # how many positive classes and negative classes we have
N = len(df) # length of Corpus
priors = (counts / N).to_dict() # create a dictionary with the count of classes over N
# we use a dictionary to create a data structure where we store the class as the key and the prior probability as the value

# conditional probability
df['text_lowercase'] = df['text'].str.lower() # lowercase all text
df['words'] = df['text_lowercase'].str.findall(r'\b\w+\b') # conver sentence to list

# one word per row
words = df[['label', 'words']].explode('words').rename(columns={'words': 'word'}).dropna(subset=['word']).reset_index(drop=True)
word_counts = words.groupby(['label', 'word']).size().unstack(fill_value=0) # these are counts for (class, word) and totals per class

# rows = class & columns = word
words_per_class = word_counts.sum(axis=1) 
# this is the vocab size
V = word_counts.shape[1]

# (count + 1) / (total_words_in_class + V)
cond_probs = (word_counts + 1).div(words_per_class + V, axis=0)


# need to create model.csv
rows = []


# this is using prior
for class_ in cond_probs.index:
  rows.append({
    'type': 'prior',
    'class': class_,
    'word': '*',
    'prob': round(float(priors[class_]), 4),
    'log_prob': round(float(np.log(priors[class_] + 1e-15)), 2),
    'count': int(counts[class_]),
    'total_words': int(words_per_class.get(class_, 0)),
    'V': int(V),
    'N_docs': int(N),
  })

# this is using conditional probability
for class_ in cond_probs.index:
  class_words = int(words_per_class[class_])
  for w in cond_probs.columns:
    prob = float(cond_probs.loc[class_, w])
    count = int(word_counts.loc[class_, w])
    rows.append({
      'type': 'conditional', # conditional row
      'class': class_,
      'word': w,
      'prob': round(prob, 4),
      'log_prob': round(float(np.log(prob + 1e-15)), 2),
      'count': count,
      'total_words': class_words,
      'V': int(V),
      'N_docs': int(N),
    })

# create the dataframe for our model csv
# we will output the learned classification model (all the above probabilities)
model_df = pd.DataFrame(rows).sort_values(by=['type', 'class', 'word']).reset_index(drop=True)
model_df.to_csv('model.csv', index=False)



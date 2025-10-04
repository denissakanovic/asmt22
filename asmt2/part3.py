from nltk.util import pad_sequence, bigrams, ngrams, everygrams
from nltk.lm.preprocessing import pad_both_ends, flatten
from nltk.tokenize.treebank import TreebankWordDetokenizer
import nltk
import pandas as pd
from nltk import word_tokenize, sent_tokenize
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.lm import MLE
from nltk.tokenize import word_tokenize


# generate sentences with this model
def mlk_model(model, num_words, random_seed):
  # this is a ngram language model
  # num_words = max # of words 
  # random_seed = seed value for randomness

  strings = []
  for token in model.generate(num_words, random_seed=random_seed):
    if token == "<s>":
      continue
    if token == "</s>":
      break
    strings.append(token)

  return detokenize(strings)
  
if __name__ == "__main__":

  nltk.download('punkt')

  detokenize = TreebankWordDetokenizer().detokenize

  df = pd.read_excel("martin_luther_speech.xlsx", sheet_name=0, engine="openpyxl", dtype=str)
  print(df.columns.tolist())  

  col = "quote" if "quote" in df.columns else df.columns[0]

  speech_lines = [s for s in df[col].dropna().astype(str).str.strip().tolist() if s]
  speech_tokens = [word_tokenize(s) for s in speech_lines]

  sentences = []
  for line in speech_lines:
    for sent in sent_tokenize(line):
      token = word_tokenize(sent)
      if token:
        sentences.append(token)

  n = 3 # tri-gram
  data, vocab = padded_everygram_pipeline(n, sentences)
  model = MLE(n)
  model.fit(data, vocab)
  
  # generate 3 sentences
  print(f'Sentence #1:', mlk_model(model,num_words=17, random_seed=75))
  print(f'Sentence #2:', mlk_model(model,num_words=20, random_seed=54))
  print(f'Sentence #3:', mlk_model(model,num_words=23, random_seed=13))



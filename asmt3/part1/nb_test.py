# nb_predict_from_model.py
import pandas as pd
import numpy as np
import re

# tokenize our words by making them lowercase, replace ’ with ' since movie reviews can sometimes have different char apostrophe
normalize = re.compile(r"\b\w+\b", flags=re.UNICODE)
def tokenize(str_: str):
    str_ = str_.replace("’", "'").lower()
    return normalize.findall(str_)

# we load our model csv into our program
model = pd.read_csv("model.csv")
# we strip our models columns of all whitespace 
# we use str since strip function is only applicable to str
model.columns = model.columns.str.strip()

# checking if type columns is in the models columns. if not we call it "kind"
type_c = "type" # "type" is the word that we use in columns to define a words type of derivitation (conditional, prior)
model[type_c] = model[type_c].astype(str).str.strip().str.upper() # uppercase all types in model

# standardize column names
if "log_probability" in model.columns and "log_prob" not in model.columns:
    model = model.rename(columns={"log_probability": "log_prob"})
if "probability" in model.columns and "prob" not in model.columns:
    model = model.rename(columns={"probability": "prob"})

# normalize values by making the classes and words lowercase
model["class"] = model["class"].astype(str).str.strip().str.lower()
model["word"]  = model["word"].astype(str).str.strip().str.lower()

# we split up the priors and conditionals. we also use copy because we want an independent df and not reference anything.
priors_df = model[model[type_c] == "PRIOR"].copy()
conds_df  = model[model[type_c].isin(["COND", "CONDITIONAL"])].copy()

#if priors_df.empty:
#    raise ValueError("No PRIOR rows found in model.csv. Regenerate model with priors.")

# create a list of classes. we are keeping the order the same because we need to be able to use the correct index
classes = priors_df["class"].tolist()
# we get the log probs for the priors. we create a dictionary and zip the class (key) to its prob (value)
log_prior = dict(zip(priors_df["class"], priors_df["log_prob"]))

# for any unseen words the log prob per class is log(1 / total_words + V)
tw_v = priors_df.set_index("class")[["total_words", "V"]]
unseen_log_prob = {
  c: float(np.log(1.0 / (tw_v.loc[c, "total_words"] + tw_v.loc[c, "V"])))
  for c in classes
}

# we are doing log_prob lookup per class
cond_log_probs = {
  c: dict(zip(g["word"], g["log_prob"]))
  for c, g in conds_df.groupby("class")
}


# we load our test.csv file to test some reviews using our model and make a predictions
# this is good because we are using supervising training. we know the true value (y) and comparing it to our predicted value (y hat)
test = pd.read_csv("test.csv", skipinitialspace=True)
test.columns = test.columns.str.strip() # this will cover text and label    
if "label" not in test.columns: # if label not in the columns then we assign it with nothing
  test["label"] = ""
test["text"]  = test["text"].astype(str) # conver df type to str type
test["label"] = test["label"].astype(str).str.strip().str.lower() # convert to str type and make it lowecase (normalization)

# this is our prediction function
#  this will return the class (positive or negative) based on the highest log-probability.
# the text input will be a raw string
def predict_function(text: str):
    t = tokenize(text) # we tokenize/normalize our texts (lowercase, replacements, etc)
    # scores[c] = log(P(c))
    scores = {c: log_prior[c] for c in classes} # creating a dictionary and giving the key (class) its corresponding log prior value 

    # we are adding the log likelihood for each token. if the token hasnt been seen then we use the unseen word.
    # we also use laplace smoothing
    # scores[c] += sum/tokens(log P(token | c))
    for c in classes:
        lookup = cond_log_probs.get(c, {}) # this is a dictionary.  word = log(P(word|c)
        default_lp = unseen_log_prob[c] # this equation is log(1/(total words for c + V))
        for w in t:
            scores[c] += lookup.get(w, default_lp)
    
    # we are going to pick the class with the highest score
    return max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]

# we are going to run the prediction for every row in our test.csv for the whole text column 
preds = [predict_function(t) for t in test["text"]]


# this is our output dataframe. how we are going to write the file
out = pd.DataFrame({
  "text": test["text"],
  "predicted": preds,
  "actual": test["label"],
})

# we are outputting our predictions into our test_predictions.csv file
out.to_csv("test_predictions.csv", index=False)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# Summary: This python program will access data, split the data accordingly, create numeric vectors from this data,
# and create a prediction. We are using Multinomial Naive Bayes (MNB) which is specifically designed for text classification.
# The vectors are building word features that use priors and per class word likelihoods.
# These vectors are able to compute class conditional scores for each doc while using smoothing.
#


# Precision, Recall, F1-score, and Accuracy
#
# 1. Precision = TP / (TP + FP)
# In this instance, out of all the headlines that are sarcastic, how many are actually sarcastic.
#
# In NB, Precision is used to clean up false positives. 
#
# 2. Recall
# Recall measures how sensitive the model is to sarcasm.
#
# 3. F1-score
# The harmonic mean of precision and recall. It gives one score that balances false pos and false neg.
#
# 4. Accuracy
#
# In this instance, it means the proportion of all the headlines that are model correctly classified. (sacrastic + non-sarcatic)
# A High accuracy reflects our hit rate and gives us insight on our models ability to predict correctly.
#



# we are reading the json file and assigning it to df
df = pd.read_json("Sarcasm_Headlines_Dataset.json", lines=True)

# look at the data and look at the columns, values (1 or 0) for sarcastic, etc
print(df.head())
print(df["is_sarcastic"].value_counts())
print('\n\n')

# we have to process and split up the json file
# our feature is the headline and the raw text will be turned into a vector of numbers
headline = df["headline"] 
# our label is if its sacrastic (1 = sarcastic, 0 = not sarcasti)
label = df["is_sarcastic"]  

# TRAIN/TEST SPLITTING:
# Naive Bayes learns from P(word|class) and class
# we use test for supervising training so we can compare our prediction to an actual true value. 
# we split the data into a training set to fit the model
# our test size keeps 30% of data for testing
# random state makes our split reproducible: 
h_train, h_test, l_train, l_test = train_test_split(headline, label, test_size=0.3, random_state=36)

# this vectorizer converts raw text into a sparse matrix of tf-idf features
# we remove stop words in this instance english means all the common english words(and, is, of)
# we cap the V to 5k features for speed. I think 5k is enough. Also, the example had 5k.
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)

h_train_tfidf = vectorizer.fit_transform(h_train) # this will learn the vocab and idf from train set 
# h_train will see the words that exist and how common they are

# h_test will apply what h_train is doing but to the test instead 
h_test_tfidf = vectorizer.transform(h_test)

# Multinomial Naive Bayes:
# Independent of one another.
# MNB will find the specific word features needed based on multinomial distribution within each class
nb = MultinomialNB(alpha=1.0) # alpha=1.0 is Laplace smoothing and we need it to prevent 0 probabilities
nb.fit(h_train_tfidf, l_train) # This will learn the P(class) and P(word|class) from training data

# these are the outputs from the predicted class (0, 1) for each test headline.
l_pred = nb.predict(h_test_tfidf)


# Part 3) End Of Program Explanations:
# What does classification_report() do and how does it measure classification performance?
# classification_report() prints the precision, f1 score, and recall per class.
# These metrics: precision, f1 score, and recall are used to evaluate each classes performance.
# it tries to minimize the number of false positives that appear in the classifier. 
# Also, we have the support which is the number of true instances for that class. It tells how many data points are
# being considered for calculating the metric for that class.
# Another thing, it gives us averaged metrics (macro, and weighted average) The macro average is average of each metric
# for all the classes. weighted average = (1/support)(sum(N times, i = 1)(support of classi * metric for classi)).


# Compare performance of Naive Bayes classifier from Part 1 and Part 2.
# 3-5 Key Insights:
# The variance is lower in Part 2. In Part 1, each words probability was estimated by P(word|class) which varied alot based on
# the train/test splits. Part 2, we trained a much larger set. This might have been a reason why the performance was better.
# More efficient smoothing.
#
# We don't rely on raw counts and tokenization. We use vectorizers to handle preprocessing. (stop word removal, normalization)
# This is cleaner and better for representing our data. 
#
# We are using scikit learn libraries which are optimized to deal with sparse matrices. In Part 1, we were using computing every
# single probability and storing it in model.csv. The vectorized approach is faster.
#
# In Part 2, we used precision, recall, accuracy, f1, and in Part 1, we only used accuracy. We have better accuracy in Part 2 because we have more of a balanced metric system. 
#
#







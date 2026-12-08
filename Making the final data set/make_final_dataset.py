import nltk
from gutenberg_cleaner import simple_cleaner
import pandas as pd
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk import pos_tag,  RegexpParser
from nltk.stem import WordNetLemmatizer
import pandas as pd
import numpy as np

# Downloading nltk requirement files
nltk.download("wordnet")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("averaged_perceptron_tagger_eng")

# Reading the ratings data set
ratings_dataset = pd.read_csv("books_ratings_full.csv")
# Empty list to store the average sentence lengths
average_sentence_length = []
# Empty list to store the standard deviation of sentence lengths
sd_sentence_length = []
# Empty list to store the proportion of unique adjectives
unique_adjectives = []
# Empty list to store the proportion of unique verbs
unique_verbs = []
# Empty list to store the proportion of noun verb adjective sentence structures
noun_verb_adjective = []
# Empty list to store the entropy of basic sentences
entropy_sentences = []
# Function to make the final data set
def make_dataset():
    #
    lemmertizer = WordNetLemmatizer()
    # Looping through each etext number
    for i, number in enumerate(ratings_dataset["Etext_Number"]):
        try:
            # Open the current book file for etext number
            f = open("books/"+str(number)+".txt", "r")
        except:
            # If the file doesn't exist then each list gets a NA value
            average_sentence_length.append(pd.NA)
            sd_sentence_length.append(pd.NA)
            unique_adjectives.append(pd.NA)
            unique_verbs.append(pd.NA)
            noun_verb_adjective.append(pd.NA)
            entropy_sentences.append(pd.NA)
            # Continue to next etext number
            continue
        # Empty list for the entropy of basic sentences for the current book
        values_for_entropy = []
        # Reading all the book's text
        full_text = simple_cleaner(f.read())
        # Setting all text to lowercase
        full_text = full_text.lower()
        # Splitting the text into words
        words = word_tokenize(full_text)
        # Splitting the text into sentences
        sentences = sent_tokenize(full_text)
        # Getting tags for words e.g. an adjective or verb etc.
        words_tokens = pos_tag(words)
        # Tokenizing each sentences into words
        sentences_cleaned = [word_tokenize(sent) for sent in sentences]
        # Setting all words in each sentence to their root form while omitting punctuation
        sentences_cleaned = [[word for word in sent if lemmertizer.lemmatize(word).isalnum() and word != "deleted"] for sent in sentences_cleaned]
        # Getting each length of each sentence
        sentence_lengths = [len(sent) for sent in sentences]
        # Appending the average sentence length
        average_sentence_length.append(np.mean(sentence_lengths))
        # Appending the standard deviation of the sentence lengths
        sd_sentence_length.append(np.std(sentence_lengths))
        # Getting all adjectives from tokenized words
        num_adjectives = [token[0] for token in words_tokens if token[1] == "JJ" or token[1] == "JJR" or token[1] == "JJS"]
        # Appending the proportion of unique adjectives
        unique_adjectives.append(len(set(num_adjectives)) / len(num_adjectives))
        # Getting all verbs used
        num_verbs = [token[0] for token in words_tokens if token[1] == "VB" or token[1] == "VBD" or token[1] == "VBG" or token[1] == "VBN" or token[1] == "VBP" or token[1] == "VBZ"]
        # Appending the proportion of unique verbs
        unique_verbs.append(len(set(num_verbs)) / len(num_verbs))
        # Getting tags for words e.g. an adjective or verb etc. for each tokenized sentence
        pos_tagged_sentences = pos_tag(sentences)
        # Counting all noun verb adjective sentences and adding it list for entropy by calling the function written to do it
        get_sentence_matches(values_for_entropy, "NVA:{<(NN|NNS|NNP|NNPS)><(VB|VBD|VBG|VBN|VBP|VBZ)><JJ|JJR|JJS>}", pos_tagged_sentences)
        # Appending the proportion of unique noun verb adjective sentences used
        noun_verb_adjective.append(values_for_entropy[0]/len(pos_tagged_sentences))
        # Counting noun, verb, noun, noun sentences and adding it to list used for the entropy by calling the function written to do it
        get_sentence_matches(values_for_entropy, "NVNN:{<(NN|NNS|NNP|NNPS)><(VB|VBD|VBG|VBN|VBP|VBZ)><(NN|NNS|NNP|NNPS)><(NN|NNS|NNP|NNPS)>}", pos_tagged_sentences)
        # Counting all noun, verb, noun, adjectives sentences used and adding it to list used for the entropy by calling the function written to do it
        get_sentence_matches(values_for_entropy, "NVNA:{<NN|NNS|NNP|NNPS><(VB|VBD|VBG|VBN|VBP|VBZ)><(NN|NNS|NNP|NNPS)><JJ|JJR|JJS>}", pos_tagged_sentences)
        # Calling the function to calculate the entropy
        calculate_entropy(values_for_entropy, sum(values_for_entropy))
        # Just a statement to check how many books have been done in code
        print(i + 1)
        # Closing the current books file
        f.close()

# Function to get the number of occurrences of sentence structures
def get_sentence_matches(current_list, pattern, pos_tagged_sentences):
    # A variable storing the text pattern to look for
    chunk_parser = RegexpParser(pattern)
    # Getting the matched sentences
    num_matched = chunk_parser.parse(pos_tagged_sentences)
    # Counting the number of matched sentences
    current_list.append(len(num_matched))

# A function to calculate the entropy
def calculate_entropy(current_list, sentences_length):
    # Getting the proportion of each sentence structure used
    proportions = [value/sentences_length for value in current_list]
    # Getting the entropy
    entropy_sentences.append((-sum([x*np.log(x) for x in proportions])))

# Calling the make data set function
make_dataset()
# Making the final data set
final_dataset = pd.DataFrame({"Unique Adjectives" : unique_adjectives, "Unique Verbs" : unique_verbs, "Noun Verb Adjective" : noun_verb_adjective, "Entropy Sentences" : entropy_sentences, "Average Sentence Length" : average_sentence_length, "SD Sentence Length" : sd_sentence_length,  "Average Rating" : ratings_dataset["Average_Rating"], "Genre" : ratings_dataset["Genre"], "Etext_Number" : ratings_dataset["Etext_Number"]})
# Saving the data set as a .csv file
final_dataset.to_csv("final_books_dataset.csv", index = False)
# A message to say the code execution has finished
print("DONE!")
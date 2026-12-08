import pandas as pd
import numpy as np

# Reading the gutenberg metadata file keeping only the etext numbers, titles and languages features
metadata = pd.read_csv("gutenberg_metadata.csv")[["Etext Number", "Title", "Language"]]
# Selecting all English books
metadata = metadata[metadata["Language"] == "en"]
# Dropping the language column
metadata = metadata.drop("Language", axis = 1)
# Reading the young adults books data set
data_books1 = pd.read_json("goodreads_books_young_adult.json", lines=True)[["title", "average_rating"]]
# Creating a new code for young adult books
data_books1["Genre"] = "YA"
# Reading the romance books data set
data_books2 = pd.read_json("goodreads_books_romance.json", lines=True)[["title", "average_rating"]]
# Creating a new code for romance books
data_books2["Genre"] = "R"
# Reading mystery, thriller and crime books data set
data_books3 = pd.read_json("goodreads_books_mystery_thriller_crime.json", lines=True)[["title", "average_rating"]]
# Creating a new code for mystery, thriller, and crime books data set
data_books3["Genre"] = "MTC"
# Reading fantasy, paranormal books data set
data_books4 = pd.read_json("goodreads_books_fantasy_paranormal.json", lines=True)[["title", "average_rating"]]
# Creating a new code for fantasy and paranormal books
data_books4["Genre"] = "FP"
# Concatenating all of the books datasets
ratings_data = pd.concat([data_books1, data_books2, data_books3, data_books4], ignore_index=True)
# Converting all titles in the books data set to lower case
metadata["Title"] = metadata["Title"].str.lower()
# Converting all titles in the metadata dataset to lower case
ratings_data["title"] = ratings_data["title"].str.lower()
# Renaming Etext Number column in metadata dataset
metadata.rename(columns={"Etext Number": "Etext_Number"}, inplace=True)
# Renaming the average_rating and title columns in the ratings data set
ratings_data.rename(columns={"average_rating": "Average_Rating", "title" : "Title"}, inplace=True)
# Merging metadata and books ratings data sets by title
books_ratings_full = pd.merge(metadata, ratings_data, on = "Title", how = "left")
# Dropping all unmatched metadata and books entries
books_ratings_full = books_ratings_full.dropna()

# Empty list for average ratings
average_rat_new = []
# Empty list for new genre code
genre_new = []
# Loop through unique titles in combined data set
for title in books_ratings_full["Title"].unique():
    # Get all books in the combined data set with the current looped title
    books_ratings_sub = books_ratings_full[books_ratings_full["Title"] == title]
    # Averaging the ratings and adding to a list
    average_rat_new.append(np.mean(books_ratings_sub["Average_Rating"]))
    # Dropping all genre duplicates
    books_ratings_sub = books_ratings_sub.drop_duplicates("Genre")
    # Sorting the selected data in alphabetical order for their genre column
    books_ratings_sub = books_ratings_sub.sort_values(by = "Genre")
    # Joining each unique genre with / between each storing them in a list
    genre_new.append("/".join(books_ratings_sub["Genre"]))

# Dropping all entries in the combined data set with duplicate titles
books_ratings_full = books_ratings_full.drop_duplicates("Title")
# Setting the new average ratings found
books_ratings_full["Average_Rating"] = average_rat_new
# Setting the new genre labels
books_ratings_full["Genre"] = genre_new
# printing the number of unique genres
print("Unique genres: " + str(books_ratings_full["Genre"].unique()))
# Printing the final data set length
print("Final data set length: " + str(len(books_ratings_full)))
# Getting the first few entries of it
print(books_ratings_full.head())
# Saving the ratings data set as a .csv file
books_ratings_full.to_csv("books_ratings_full.csv")

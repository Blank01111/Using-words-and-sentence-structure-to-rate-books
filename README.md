# Using words and sentence structure to rate books

## Introduction

In this analysis, we will use data from (75,000+ Gutenberg books and metadata 2025, no date) to collect information from 2094 of them. The information collected are the proportion of unique adjectives and verbs used, the proportion of sentences with a noun then a verb then an adjective in them together, the entropy of basic sentences, the average sentence length, the standard deviation of the sentence lengths, and the genre. Using hierarchical modelling, we will look at how the average ratings are possibly distributed based on which genre. Finally, we will use Bayesian linear regression to try and find a relationship between all the variables, but genre, and average ratings. 

## Creating our data sets

The data set for the Gutenberg project does not contain average ratings. In fact, it only contains 2 columns we need, namely the title of the book, and the e-text number e.g. e-text number 1 means the book is in the 1.txt file. The data set we will use for average ratings comes from (Goodreads datasets, no date) which is a massive source of average ratings for books.  A benefit of this source is that the files are separated by genre, so when we read each file, we can add a genre column easily. Note, the data sets for the books are not included in this GitHub repository, and neither is the Gutenberg project metadata file due to their size being too big. The genres and their codes in brackets are young adults (YA), romance (R), mystery thriller crime (MTC), and fantasy paranormal (FP).  

The first thing we did was used the Gutenberg project metadata’s language code variable to only include English books. We then read in the ratings file with a genre added to each as described above. We then combined these book ratings files. The titles for all the books in this file and the Gutenberg metadata file were set to lower case and matched by the title of both datasets combined into our final ratings data set. We then have the title, e-text number, genre, and average ratings of all titles in both data sets that were combined. 

With this final data set we still had one more problem the books titles were not unique. Several books were in many of the ratings data sets, and the Gutenberg project had repeated titles. We then averaged each rating and only kept 1 entry per book. For the new genre column, if the books were in the young adult and romance category say we created a new code of R/YA. We did this for each book with different codes for which genre files they were in. With this data set, we used Python’s nltk library to collect the variables for our final model. Please note that when running this code, it will take a long time to run. We used the simple cleaner function from the Gutenberg cleaner library. This removes most of the not needed text but not always all of it. This created uncertainty inside the data set that we will have to deal with properly. We will return to this point later. 

The sentence structures used for the entropy are: 
* Noun + Verb + Adjective
* Noun + Verb + Noun + Noun
* Noun + Verb + Noun + Adjective

I chose these sentences as they are the basic building blocks of English writing and literature. Other sentence structures like noun + verb + noun were not used as we would double count sentences like the sentence, we chose namely noun + verb + noun + noun. We will use the Shannon entropy as it is a simple measure of the amount of variability present inside the values. 
## Exploratory data analysis

### Potential outliers

Looking at the average sentence lengths, we have a maximum of 3693. This is huge and incredibly unlikely. Looking at the books with this value, we found they were all foreign books. We then removed these observations. Looking at all books with an average sentence length greater than 200, we found 2 things. First, there were books with more than we wanted with legal text not fully gone, chapter indexes we don’t want, and long introductions that are not needed. We kept these books as, I'm sure; if we were to inspect other books, we would find similar things. We also found other books just had legal text and nothing out. These ones we removed. 

There are also books with the proportion of sentences with a noun followed by a verb, then an adjective is 1. When investigating these 5 books, just had a short description about its eBook. These were removed. Others were songs or poems. I decided to keep these books to keep the variability of the data. 

### Visualising the data

#### Proportion of unique adjectives

<img width="866" height="546" alt="Screenshot From 2026-12-09 13-26-23" src="https://github.com/user-attachments/assets/a01e681f-f209-4b5f-ae8b-805930bad2e9" />

<img width="867" height="560" alt="Screenshot From 2026-12-09 13-27-17" src="https://github.com/user-attachments/assets/caf96a12-05d1-4e07-9028-a84edfdd0a15" />

The distribution of the proportion of unique adjectives is extremely right-skewed. It has a mode at about the 0.22 to 0.27 interval showing most books have a relatively small proportion of unique adjectives. The mean and median proportion were 0.3226 and 0.2691 respectively. With a relatively large standard deviation (0.1478) and interquartile range (0.1837), its distribution is spread out. Its boxplot labels several large proportions as potential outliers. Its maximum was 0.8462 and its minimum was 0.0894. 

#### Proportion of unique verbs

<img width="867" height="560" alt="Screenshot From 2026-12-09 13-30-41" src="https://github.com/user-attachments/assets/4d0ca9b2-ff9a-45ff-8d03-ed1a12ea618a" />


<img width="867" height="560" alt="Screenshot From 2026-12-09 13-31-30" src="https://github.com/user-attachments/assets/e6b9256f-aee5-4958-b7e9-319b00cfa29b" />

Like adjectives, the proportion of unique verbs is very right-skewed with a mode of about 0.1, a mean of 0.2312, and a median of 0.1800. The mean being much higher than the median shows just how right-skewed it is. With a small median, most of the verbs in our books' samples are not unique. The minimum was 0.0510, which means the verbs were very repetitive and the maximum was 0.7736. From the boxplot, many books were classed as outliers having larger than expected unique verbs. 

#### Proportion of sentences with Noun + Verb + Adjective pattern

<img width="867" height="560" alt="Screenshot From 2026-12-09 13-39-40" src="https://github.com/user-attachments/assets/dedddf4a-cf78-488c-911c-6210e52fd02f" />

<img width="867" height="560" alt="Screenshot From 2026-12-09 13-39-54" src="https://github.com/user-attachments/assets/80d1ab97-4072-4e23-ab43-04b10c3c4790" />

From the histogram of the proportion of sentences with structure noun then verb then adjective, is very symmetric. The mean (0.9354) being almost identical to the median (0.9347) supports this. With a minimum of 0.8491, it seems all of the books in this data set are very descriptive as you would hope. This variable is not very spread out though with a standard deviation of 0.0211 and interquartile range of 0.0269. From the boxplot, a few of the higher and lower observations are marked as potential outliers. 

#### Entropy of basic sentences

<img width="867" height="560" alt="Screenshot From 2026-12-09 14-21-28" src="https://github.com/user-attachments/assets/9dda5f2d-20e7-453c-b3fc-013f579e07ec" />

<img width="867" height="560" alt="Screenshot From 2026-12-09 14-21-37" src="https://github.com/user-attachments/assets/2f0d49a1-d60e-42b1-ac3a-49218b9fd75a" />

The entropy of basic sentences is extremely left-skewed though with very little variability. Its standard deviation (0.0003) and interquartile range (0.0004) show how little the books vary with this variable. This means each book seems to be as varied and surprising as each other in terms of basic sentence structures. With an average Shannon entropy of 1.0981, the basic sentences are relatively spread out and uncertain. From the boxplot, we can see a large proportion of observations were classed as possible outliers most likely due to the dismal spread of this variable. 

#### Average sentence length

<img width="867" height="560" alt="Screenshot From 2026-12-09 14-37-17" src="https://github.com/user-attachments/assets/411c4bc0-4b53-4794-b971-a2a3fd38a7a6" />

<img width="867" height="560" alt="Screenshot From 2026-12-09 14-37-24" src="https://github.com/user-attachments/assets/25eea50c-22bb-49c1-a231-d6618f481ead" />

The distribution of average sentence length is extremely right-skewed. Its standard deviation (31.9981) and interquartile range (34.6426) indicate it is very spread out. With an average sentence length of 91.6486 and median 84.5800 are on the much longer side. This is no surprise as the Gutenberg project only has more old fashion books which tend to have longer sentences. Its maximum value was 302.7414, which is huge, and a minimum of 29.7171 is still reasonably large. A quick note is that some unnecessary text was kept even after cleaning, which does not tend to have full stops. These could possibly correspond to books having a much larger sentence length on average. Unsurprisingly, many of the books with large average sentence lengths are flagged as possible outliers. 

#### Standard deviation of sentence lengths

<img width="867" height="560" alt="Screenshot From 2026-12-09 14-52-38" src="https://github.com/user-attachments/assets/ece7dc26-9ac1-4333-a95b-538fe010ce28" />

<img width="867" height="560" alt="Screenshot From 2026-12-09 14-52-49" src="https://github.com/user-attachments/assets/0628c330-03b5-48f7-b6c9-248f8dd20e26" />

The histogram for the standard deviation of sentence lengths is extremely right-skewed. Its mean of 74.6925 and median of 67.5212 show a lot of variability of the sentence lengths of our books. Again, this could easily come down to the unwanted text in our books not being removed properly. The variability of sentence lengths of these books seem to change drastically from book to book with this variable having a large interquartile range of 28.6292 and standard deviation of 33.8035.  The maximum here is 502.199 which is huge but when inspecting the text of this book it was deemed to be fine and can be used for analysis. Unsurprisingly, many of the higher standard deviations of sentence lengths were flagged as potential outliers by the boxplot. 

#### Average rating

<img width="867" height="560" alt="Screenshot From 2026-12-09 15-00-29" src="https://github.com/user-attachments/assets/b46d84ec-c284-460e-8718-923700f65348" />

<img width="867" height="560" alt="Screenshot From 2026-12-09 15-00-42" src="https://github.com/user-attachments/assets/673c8ed0-e255-4b5e-8bf4-4a2084fa0266" />

The average ratings of books seem to be quite symmetric with the mean (3.7054) being like the median (3.72). With quite a small standard deviation (0.3582) and interquartile range (0.4219), the average ratings for these books are not too spread out from one another. The minimum or worst book had an average rating of 1.33 while the best had a perfect rating of 5 out of 5. Books with smaller and larger than expected average ratings have been classed as potential outliers by the boxplot. 

#### Genre

<img width="867" height="560" alt="Screenshot From 2026-12-09 15-08-19" src="https://github.com/user-attachments/assets/cb98b97a-6a57-405f-bf53-19139071fa30" />

The genres FP (Fantasy Paranormal), MTC (Mystery Thriller Crime), and R (Romance) all had considerably larger counts than the others meaning these are the most prevalent genres in our sample. The rest have counts of less than 100. The least number of observations was the genre FP/MTC/YA (Fantasy Paranormal/Mystery Thriller Crime/ Young Adult) with only 18 occurrences. 

#### Correlations

<img width="895" height="565" alt="Screenshot From 2026-12-09 15-13-40" src="https://github.com/user-attachments/assets/0dcd0723-8e9d-41f9-b1b7-98a2c0b380c7" />

The proportion of unique adjectives and unique verbs are the most linearly correlated variables with correlation 0.9517. This means that as the proportion of unique adjectives increases, the proportion of unique verbs increases linearly as well. The proportion of sentences with structure noun + verb + adjective and entropy have correlation 0.9396. So as one increases, so does the other. This is not too surprising given that the proportion of sentences with noun + verb + adjective is used to calculate the entropy. With a correlation of 0.7707, average sentence length and standard deviation of sentence length increase linearly together quite strongly. None of the variables are closely correlated with average rating each having a scatterplot of no or an unknown pattern. 

## Methods

Here we have 2 areas of variability. The first is in the uncertainty we have from the data itself that you have in any analysis. The second is the accuracy of the data due to things like non-removal of unwanted text. I feel moving forward that treating our random variables as known and fixed is not a good idea due to the second area of variability. Instead, we will treat them as uncertain; that is a Bayesian approach. This will give us a method to assess and hopefully make sense of this dataset. 

### Hierarchical modelling

In hierarchical modelling, we assume our data comes from a shared distribution that depends on another factor. An example of this is the probability of patients passing away. This proportion could easily be different by hospital so for each we could have a model that has the same underlying distribution but also different likely values and parameters. We assume a base distribution for each possible parameter which then gets changed (or updated) by our observed data to a new one. We can say that the proportions of the different hospitals have an unknown variance based on what we believe. We can go further by specifying priors for the new parameter values and so on. These are the building blocks of hierarchical modelling. This resulting model will give probability distributions for all the variables we assume are unknown. This requires either integrating the final distributions analytically (so they have probabilities between 0 and 1) or sampling and analysing these samples. 

#### Setting up our model

In our first model, we assume our data comes from a normal distribution. Even though a normal distribution takes values in all the real numbers and books, ratings are only between 0 and 5, I still feel this is a reasonable approximation assuming it has the right variance. This normal distribution has a precision (the reciprocal of the variance) of $\Psi$ and a different mean for each genre that book belongs to. The distribution of these means I feel has an average of 3.5 as I feel this is the midpoint of books ratings in general. This distribution is assumed to be normal as well with precision $\tau$. Precision is used generally in Bayesian statistics due to the convenience of building the models and priors. 

For $\Psi$ (the mean of our data distribution) I believe that it is on average 5 (variance is on average 0.2) and the spread of this precision is 2. This means that 95% of the time $\Psi$ is between 0.8834 and 3.0161 (or the variance is between 1.3199 and 0.3316) which on looking at the distribution of the average rating and that it can only be between 0 and 5 seems reasonable. If we are wrong, the variance being large enough and the amount of data we have will be updated by our model. The assumed mean and variance of $\Psi$, we get the prior $\Psi \sim Gamma(3.2, 0.8)$. 

<img width="857" height="510" alt="Screenshot From 2026-12-10 06-37-11" src="https://github.com/user-attachments/assets/03dece0a-5133-4144-983b-9c0bc07df9c4" />


On average I feel $\tau$ (the variance of our means for the different genre models) is 4 or on average the variance of the means is 0.25 and the variance is 5. This puts 95% of the variance of the means between 0.1230 and 0.3811. This feels reasonable as I expect the means to vary but not much due to the interconnectivity of the genres (FP and FP/MTC) for example. This gives us a prior of $\tau \sim gamma(0.025, 12.5, 2.5)$. 

<img width="857" height="510" alt="Screenshot From 2026-12-10 06-37-03" src="https://github.com/user-attachments/assets/587798b8-0644-44cb-8d73-871d5813598e" />

Here our model is: 

$$
Y_i \mid \mu_j, \Psi, \tau \sim N(\mu_j, \frac{1}{\Psi})
$$

$$
\mu_j \mid \Psi, \tau \sim N(3.5, \frac{1}{\tau})
$$

$$
\tau \sim Gamma(3.2, 0.8)
$$

$$
\Psi \sim Gamma(12.5, 2.5)
$$

#### Simulating the data

Due to not being able to calculate this resulting distribution analytically, we will use Gibbs sampling. This approach takes samples for each distribution in turn. We simulate a value of $\tau$ which in turn is used for the means of the average ratings for each genre, which is combined with the sample of $\psi$ used for the data distribution. 

We use runjags in R. We have 2 hyperparameters for this function we planned to experiment with. The first is the burn in period, which is the number of samples we take until we start keeping samples. We also wanted to experiment with the thin value which if set to 5 say only keeps every 5th sample. These are to ensure that the samples converge to our wanted distribution. We used 3 chains, meaning we obtained 3 sets of samples. 

On testing my code though, the distribution converged with burn in period of 0 and thin of 1. This can be seen from the trace plots (the samples plotted as lines for each iteration) that fluctuate randomly above and below a value as we would expect. The autocorrelation plot (which shows how related to the previous sample each is) was fine as well. It drops almost immediately down near 0.  

<img width="913" height="561" alt="Screenshot From 2026-12-10 06-39-01" src="https://github.com/user-attachments/assets/9dc03e2a-d0d7-48bf-bdae-771653f7839c" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 06-39-21" src="https://github.com/user-attachments/assets/96bf5fb5-4dbc-46b7-8b11-98356a134494" />

#### Analysing our posteriors

Again, the abbreviations of the genres are Young Adults (YA), Romance (R), Mystery Thriller Crime (MTC), and Fantasy Paranormal (FP). 

The samples for $\mu_2$ (FP/MTC) and $\mu_{15}$ (YA) are very similar with average ratings centred about 3.7174 and 3.7284 respectively. The YA books have a higher variance of 0.0773 resulting in a larger 95% confidence interval of (3.5763, 3.8791). For FP/MTC average ratings it is much narrower with standard deviation 0.0169 and 95% confidence interval (3.6852, 3.7512). This suggests that under the model, YA books are rated on average about the same as FP/MTC books but have higher variation in ratings for YA books. 

<img width="913" height="561" alt="Screenshot From 2026-12-10 07-07-56" src="https://github.com/user-attachments/assets/cabd6e0f-7d56-47d8-91f3-161791e04c06" />

Average ratings for FP/MTC/R, R/YA, MTC/YA, MTC/R/YA, MTC/R, and FP books all are centred around about the same ratings with means 3.7701, 3.7803, 3.7827, 3.7666, 3.7762, and 3.7403 respectively. So, across all genres, MTC/R/YA books seem to be rated the highest on average according to this model. In fact, it is the most spread-out book genre under this model. MTC/YA books have ratings spread out the most with standard deviation 0.0640 and 95% confidence interval (3.6400, 3.8917). This suggests that it has the most spread-out ratings of this group. The genres of FP/MTC/R, R/YA, MTC/YA, MTC/R, and FP have standard deviations and 95% confidence intervals 0.0354 (3.7019, 3.8407), 0.0591 (3.6646, 3.8959), 0.0382 (3.7101, 3.8596), 0.0537 (3.6727, 3.8824), and 0.0154 (3.7108, 3.7703).  

<img width="913" height="561" alt="Screenshot From 2026-12-10 07-32-15" src="https://github.com/user-attachments/assets/09deb863-c11a-40ce-8c49-0bbdd2ac9228" />

The average ratings of the genres FP/R/YA, FP/YA, and MTC have are distribution with similar centres with sample means 3.8029, 3.7958, and 3.7907 respectively. FP/R/YA seems to be the most popular genre from this posterior, above all the others. It is also the most variable in this subgroup with standard deviation and 95% interval 0.0616 (3.6790, 3.9210). The standard deviations and 95% confidence intervals for FP/YA and MTC genre books are 0.0353 (3.7230, 3.8613) and 0.0418 (3.7050, 3.8698) respectively. 

<img width="913" height="561" alt="Screenshot From 2026-12-10 07-49-55" src="https://github.com/user-attachments/assets/a90a1d9b-4763-4817-b44e-b22569590379" />

The remaining genres are FP/MTC/R, FPMTC/R/YA, FP/R, and R have means 3.6815, 3.6249, 3.5804, and 3.6620 respectively. FP/MTC/R, FPMTC/R/YA, FP/R, and R have standard deviations and 95% confidence intervals 0.0431 (3.5961, 3.7645), 0.0139 (3.5986, 3.6532), 0.0411 (3.4990, 3.6602), and 0.0546 (3.5529, 3.7662) respectively. 

Pretty much all of these genres and their distributions do have very similar distributions though indicated by their similar means. This is worth saying as this needs to be considered when reading the interpretation before as it is loosely speaking. It is also worth noting that from our exploratory data analysis, the genres FP, MTC, and R have a lot more data entries than the others making possibly their posterior distributions more reliable than the others. 

The posterior for $\tau$ (the precision of the means for each genre) has an average value of 8.8605 and 95% confidence interval (8.3148, 8.8561). This illustrates how little the means for the different genres distributions vary. $\tau$ is not variable either with standard deviation 0.2752. This shows how certain our model is for this variable. 

<img width="913" height="561" alt="Screenshot From 2026-12-10 08-12-58" src="https://github.com/user-attachments/assets/042722d2-4fec-4120-b7bf-eb9b671682d0" />

$\Phi$ (the precision for the average ratings of the books under this model) has a similar mean of 8.5607. It is a lot more variable with standard deviation 2.6589 which is reflected inside its 95% confidence interval (3.9051, 13.9880). This shows our model is not very certain about this value. 

<img width="913" height="561" alt="Screenshot From 2026-12-10 08-13-13" src="https://github.com/user-attachments/assets/5e16e322-7a4f-4b19-a2e6-63da14c9c541" />

### Bayesian linear modelling

#### The model

The variable Genre will not feature in this part of the analysis

A linear model is written as $Y_i = \alpha + X_{i,1}\beta_1 + X_{i,2}\beta_2 + \cdots + X_{i,j}\beta_j + \epsilon$ where $\epsilon \sim N(0, \frac{1}{\tau})$. Here again, we use precision instead of variance. In Bayesian linear regression, are final model is not a single line but a family of lines. Again, we use a prior to represent our initial beliefs. Our prior this time is: 

$$ 
\frac{1}{\tau} 
$$ 

Which is non-informative. What this means loosely speaking, is that we let the data itself decide the final model (or posterior). The final model is given by: 

$$
\alpha, \beta_1, \beta_2, \beta_3, \beta_4, \beta_5, , \beta_6 \mid X, \tau N(\hat{\underline{\beta}}, \frac{1}{\tau}X^{T}X)
$$

$$
\tau \mid X \sim Gamma\left(\frac{n - r}{2}, 0.5\right)
$$

or

$$
\tau \mid X \sim Gamma(1039.5, 0.5)
$$

where $\alpha$, $\beta_1$, $\beta_2$, $\beta_3$, $\beta_4$, $\beta_5$, $\beta_6$ are the intercept, and coefficients for the proportion of unique adjectives, the proportion of unique verbs, the proportion of sentences with structure noun + verb + adjective, entropy of basic sentences, average sentence length and the standard deviation of sentence lengths respectively. $\hat{\underline{\beta}}$ is the maximum likelihood estimation of these coefficients (what we would get if we treated the betas as constant with standard regression) and $X^{T}$ is the transpose of the data matrix excluding the genre average ratings. 

#### Analysing the posterior

For ease of use, we will sample from these distributions directly, using the $\tau$ samples in the other distribution. 


|Coefficient|Mean|Standard deviation|95% confidence interval|
|---|---|---|---|
|Intercept|74.7873|5.4983|(63.9706, 85.5105)|
|The proportion of unique adjectives|-0.0943|0.0114|(-0.1166, -0.0720)|
|The proportion of unique verbs|0.1071|0.0133|(0.0810, 0.1333)|
|The proportion of sentences with structure noun + verb + adjective|0.9156|0.0739|(0.7701, 1.0604)|
|Entropy of basic sentences|-65.5268|5.0662|(-75.4055, -55.5557)|
|Average sentence length|0.0003|0.00002|(0.0003, 0.0004)|
|Standard deviation of sentence length|0.00009|0.00002|(-0.00013, -0.00004)|

<img width="913" height="561" alt="Screenshot From 2026-12-10 08-49-44" src="https://github.com/user-attachments/assets/592f5a81-7769-469b-9d24-ebfc3e25f4e8" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 09-17-49" src="https://github.com/user-attachments/assets/eefdeef6-1002-45d1-b52e-5912b42689a7" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 09-18-16" src="https://github.com/user-attachments/assets/54bbade0-19ee-4d78-b345-94da4b8eca0d" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 09-18-45" src="https://github.com/user-attachments/assets/c60aefe7-db3b-42bd-a0d9-c631025d5713" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 09-19-21" src="https://github.com/user-attachments/assets/12d04f39-db97-4c1a-b627-d647cdd802ad" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 09-19-50" src="https://github.com/user-attachments/assets/afebcc15-38d8-43e8-92d2-e5e94a8aa8fd" />

<img width="913" height="561" alt="Screenshot From 2026-12-10 09-20-10" src="https://github.com/user-attachments/assets/4663c5d1-2b9e-416c-836e-79229132612e" />

Notice that none of the 95% confidence intervals contain 0. This means if we were to test at the 5% significance level for any of the variables if any coefficients are 0 (have no effect on the model) we couldn’t say they are. 

The intercept is the average rating if all other variables are 0. Here that is nonsensical as that would just be a completely empty book, and a rating cannot be above 5. The other mean values here determine how the average rating here determines how the average rating would change based on an increase of 1 for each variable. Here, though, due to the prior we used, would just be the predicted coefficient for just a normal linear model. 

The beauty of this approach is that we can get a more accurate model by now using the samples to predict the average rating. To do this, we calculated the predicted average rating for each set of samples (our sampled line) and then averaged all the predictions for each set of inputs. Overall, we got a RMSE of 0.3390. That is we were out on average by 0.3390 which is amazing. We still need to check the modelling assumptions though. 

#### Checking the modelling assumptions

Our assumption are as follows:
* The relationship between average rating and our predictor variables is linear.
* The error term $\epsilon$ has mean 0.
* The error term  has constant variance.
* The error term is approximately normally distributed.

<img width="898" height="493" alt="Screenshot From 2026-12-10 09-35-48" src="https://github.com/user-attachments/assets/4d2dea8c-f701-48b9-99c0-5faaf862f377" />

The residual plot above shows no pattern, and the points seem to be equally scattered above and below 0. There is no real change in the distance between the highest positive points and high negative points. It seems our first 3 assumptions are met. 

<img width="898" height="493" alt="Screenshot From 2026-12-10 09-37-45" src="https://github.com/user-attachments/assets/1608e3f2-fe35-4c21-82ec-1ab3911dfe38" />

Looking at the normal qq-plot though, we cannot say that the error terms approximately come from a normal distribution. If they were they would all lie very close to the red normal line. This is not the case for the end points which diverge a lot. We would expect some divergence though with 2086 observations; this should be less so. 

## Conclusion

In this analysis, we have used books from the Gutenberg project and ratings from good reads to build a data set based on these books. We have used a normal hierarchical model to see if we can find models for the average ratings of books based on their genre. We found that the 15 models are very similar and it is possible that there is no clear split between them. In the future though, I would like to combine some of them to get bigger (and hopefully) better splits. We used a Bayesian linear model on our other explanatory variables to predict the books' average rating obtaining an RMSE of 0.3390. This model is not valid though as the random errors were not approximately normally distributed. 

## References

75,000+ gutenberg books and metadata 2025 (no date). Available at: https://www.kaggle.com/datasets/lokeshparab/gutenberg-books-and-metadata-2025 (Accessed: August 23, 2026).

Goodreads datasets (no date). Available at: https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html?googsrc=ai-uk (Accessed: August 25, 2026).

Gelman, A. (2014) Bayesian data analysis. Third edition. Boca Raton: CRC Press (Chapman & Hall/CRC texts in statistical science).

Christensen, R. (2011) Bayesian ideas and data analysis : An introduction for scientists and statisticians / monograph. Boca Raton: Taylor & Francis.

Kolln, M. and Funk, R. (2008) Understanding English grammar. Longman.

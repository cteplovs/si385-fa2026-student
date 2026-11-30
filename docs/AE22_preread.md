# SI 385: Data Exploration

## Application exercise 22, pre-read: place members of Congress on a scale built from their tweets

*Dr. Chris Teplovs, School of Information, University of Michigan*

*For session 24, Monday November 30, 2026.*

---

This pre-read gives the data and question for session 24 and introduces the idea we will use in
class, which is a semantic scale built from word vectors.

## Data

The data are 86,460 tweets from the accounts of 433 members of the US House of Representatives,
in `data/ExtractedTweets.csv`. Each row is one tweet, with the member's party (`Party`), their
account name (`Handle`) and the text of the tweet (`Tweet`). Almost every member has 200 tweets,
and there are 222 Republicans and 211 Democrats. The tweets come from the GitHub repository
[chouhbik/Sentiment-Analysis-of-Tweets](https://github.com/chouhbik/Sentiment-Analysis-of-Tweets),
which does not say when they were collected.

## Question

> **A political reporter wants to place every member of the House on a scale built from word
> vectors of their tweets, such as one from *security* to *care*, and to describe each party by
> where its members fall. Does a scale built this way measure the idea its seed words name?**

There are no answer options. In class, each member of your team will choose an idea for a scale
and write the two lists of seed words that define it, and your team will compare what you found.
You should each choose a different idea.

## Working and submitting

Your team may work on the question together in class. Each of you should then write your own
answer in the session 24 notebook and upload your copy to *AE 22* on Canvas before the end of
class. Your answer should use the numbers from your own scale and say what your teammates' scales
added to it.

## Word vectors and semantic scales

A word vector is a list of numbers for one word, trained on a large body of text so that words
used in similar contexts have similar vectors. The similarity of two words is the cosine of the
angle between their vectors, which depends on the direction the vectors point and not on their
length.

Two lists of seed words define a direction: the average of the vectors of the first list, minus
the average of the second. A text is placed on the scale by the cosine between that direction and
the average of the vectors of its words. In SI 345 you counted words from a list to measure a
text; a scale built from vectors also responds to words that are not in either list, as long as
their vectors are close to those of the seed words.

## Reading

Session 24's reading is [*spaCy 101*](https://spacy.io/usage/spacy-101) in the spaCy
documentation.

## Optional preparation

If you have time before session 24, think about an idea you would want to place members on, two
lists of four or five words for its two ends, and which words that are in neither list a member
might use often enough to move them along your scale.

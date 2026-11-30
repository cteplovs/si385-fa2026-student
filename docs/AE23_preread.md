# SI 385: Data Exploration

## Application exercise 23, pre-read: check an LLM's description of a plot

*Dr. Chris Teplovs, School of Information, University of Michigan*

*For session 25, Wednesday December 2, 2026.*

---

This pre-read gives the data and question for session 25 and describes what you will do with an
LLM in class.

## Data

The data are the College Scorecard's bachelor's degree programs, in
`data/college_scorecard_bachelors.parquet`, which you used in session 7. The Scorecard is
published by the United States Department of Education, and this file is cut down from its June
2026 release. Each of the 70,557 rows is one field of study at one institution, with the
institution's control (public, private nonprofit or private for-profit), the median debt of the
program's graduates (`debt_median`) and their median earnings one and four years after graduating
(`earn_median_1yr`, `earn_median_4yr`). Many programs are too small for the Department to report
their debt or earnings, and 23,812 programs have both median debt and median earnings one year
after graduating.

## Question

> **A university's communications office plans to have an LLM write the descriptions of the plots
> in its reports on graduates' debt and earnings. How far can an LLM's description of the main
> pattern in a plot of these data be relied on?**

There are no answer options. In class, each of you will make one plot of these data, give it to
an LLM, ask it to describe the main pattern, and then check each of its claims against the data
in code. Your team should use different LLMs, or different prompts to the same one, so that you
can compare what you found.

You can use any chat LLM that accepts an image, including a free one, since nothing in the
exercise needs a paid account or an API key.

## Working and submitting

Your team may work on the question together in class. Each of you should then write your own
answer in the session 25 notebook and upload your copy to *AE 23* on Canvas before the end of
class. Your answer should use the claims from your own LLM's description and the results of your
own checks, and say what your teammates' results added to them.

## Reading

Session 25's reading is Bruce, Bruce and Gedeck, *AI-Assisted Statistics for Data Scientists*,
3rd ed., ch. 10 ("Generative AI and Large Language Models") and ch. 11 ("Caveats and Concerns").
The section of ch. 11 on using AI for statistical analysis is the most relevant to the exercise.

## Optional preparation

If you have time before session 25, choose a plot you would want to make of these data, and think
about how you would check, in code, a claim such as "most programs fall between $30,000 and
$50,000" or "earnings rise with debt".

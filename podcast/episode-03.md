# Episode 03: How to measure three hundred hours of talk without listening to all of it

This episode is about method. If you research journalism or media, you may have the same problem we had. There is far more audio or text than anyone can read. So how do you measure what is in it, and how sure can you be?

We had three hundred and fifty hours of a podcast. About eighteen thousand minutes. The question was how much of it is about the risks of artificial intelligence.

There were three obvious ways, and all three failed.

Listening to everything ourselves was out of reach. Having a language model read every minute would have cost about fifteen million tokens. That is more than a week of a personal subscription. And a keyword search was free, but when we tested it, it missed a third of the risk talk. Worse, it missed most in the early years, when the hosts talked about surveillance and privacy in ordinary words. So a keyword search would have made the past look calmer than it was.

Here is what we did instead, in four steps.

Step one. We wrote a one page codebook. It says what counts as talk about risk, in five kinds, and what does not count.

Step two. We tested the coders before trusting them. Seven different language model setups coded the same hundred random minutes. We compared each with the strongest model as the reference. The cheapest model was as good as models costing four times more, at the one thing that mattered, which is how much risk talk there is. It was weak on tone, so we treat tone as rough.

Step three. The big model taught a small one. The coder's labels for sixty four episodes became training data for a tiny classifier. It runs free on a laptop, in two minutes. It simply learns which words tend to come with risk talk. Words like safety, alignment, regulation and privacy. But also China and Trump, because the hosts tend to discuss those in a policy frame. It learns the show's habits, not a definition.

We tested it on episodes it had never seen. On its own it was not good enough. It was off by about six points per quarter, and it was always too low.

Step four is the part I would most like you to take away. In every quarter of the show, we drew fifty minutes at random, and had the language model code them. For those fifty minutes, we know both the classifier's guess and the coder's answer. So we know how wrong the classifier is, on average, in that quarter. Then the estimate is the classifier's guess for all minutes, plus that average error.

Survey statisticians call this a difference estimator. It has been in textbooks for decades. Because the sample is random, the answer is unbiased, however poor the classifier is. The classifier only makes the error bars narrower. Here, by about a fifth.

The whole thing cost about one million tokens instead of fifteen.

Now a correction, because a method is only as good as its checks. We coded the same three hundred and sixty minutes twice. Once inside their full episode. Once on their own, mixed with other episodes. On their own, the coder found fifteen points more risk talk. Human coders show the same effect. A sentence heard without its conversation can sound more alarming.

In the last episode I said about forty four percent of all talk was about risk. That number had mixed both ways of coding. With one consistent way, it is about forty six percent before ChatGPT, and forty seven after. So the main finding stands. The share did not change, and the kind of risk changed completely. But read the absolute level as an upper end.

If you want to reuse this, the recipe is on the new Method tab. Write the codebook first. Test the coder against something stronger. Test the classifier on material it has never seen. Draw your sample at random, and write down the seed. Code every sampled passage the same way. And put an error bar on every number you publish.

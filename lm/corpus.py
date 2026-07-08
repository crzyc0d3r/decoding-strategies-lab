"""A small built-in training corpus.

Deliberately repetitive in places (the same few phrases recur across
sentences) so that a low-order n-gram model trained on it has the kind
of strong, narrow local structure that makes greedy decoding's failure
mode -- getting stuck repeating a phrase -- actually show up, instead of
needing a real large-scale language model to reproduce it.
"""

CORPUS = """
the cat sat on the mat and the cat looked at the dog.
the dog ran to the park and the dog saw the cat sit on the mat.
the old man walked to the market to buy fresh bread and fresh milk.
the old man said the bread was good and the milk was fresh.
the river flows through the valley and the river feeds the lake.
the lake is calm in the morning and the lake is calm at night.
the children played in the park while the sun set over the hills.
the sun set slowly and the sky turned orange over the quiet hills.
the scientist studied the data and the scientist wrote a report.
the report explained the results and the results were clear.
the baker opened the shop early and the baker sold warm bread.
the warm bread smelled good and the shop filled with happy customers.
the traveler walked along the road and the road led to the coast.
the coast was rocky and the waves crashed against the rocky coast.
the teacher explained the lesson and the students asked good questions.
the good questions led to a long and interesting discussion in class.
"""

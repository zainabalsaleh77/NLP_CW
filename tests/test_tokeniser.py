import bm25s
import Stemmer

stemmer = Stemmer.Stemmer("english")

text = [
    "The magazines were started by different publishers.",
    "Arthur published a magazine in 1844."
]

tokens = bm25s.tokenize(
    text,
    stopwords="en",
    stemmer=stemmer,
    return_ids=False
)

print(tokens)
# A numerical chapter index for first mentions

[Plan](GLIMPSE.md) · [Order equation](THEORY.md#770-reading-the-order-of-hints-through-a-differential-equation) · [Previous reader](SURPRISE.md)

Use the previous [English tokenization](src/landmarks.py) restricted to letter and digit runs of at least two ASCII characters. Lowercase and apply the same stemmer. Within a chapter each such token occupies one position. Use the center of that position as a fraction of chapter length. A reader who wants to read the chapter still needs the edition. The index alone cannot reproduce whole words.

For each term present in each chapter keep its posting, keyed by stem and carrying the ordinal number of that chapter. Keep a shared dictionary for the book. Include a comparator in double precision for [the earlier variance score](RECOGNITION_SELECTION.sha256). Write all other columns in single precision. Use the existing frozen CatBoost predictor only in the common comparator. Its training included the fitting panel, which may bias that feature on fitting requests. Include a control independent of the predictor. No vocabulary from the reference descriptions or interaction with other queries is permitted. Make the writer one-way from chapter text. It cannot depend on the order in which the user supplies questions.

For $n$ chapters, let $f$ be a term's within-chapter count, $d$ the number of chapters containing it, $g$ the total count across the book, $L$ the chapter length and $N$ the length of the concatenated chapters. Let $u=.25+\log((n+1)/(d+1))$, $w=(1+\log f)u$. Store
- the earlier normalized score for this posting using $w$,
- the simple alternative $w/\sqrt{\sum w^2d/n}$, with the sum over that chapter's terms, plus BM25 and cosine TF-IDF scores with the query factor of inverse frequency already included,
- $u$, $w$, $u^2$, $\log(1+fN/(850g))$, $\log((f+200g/N)/((L+200)g/N))$, and an indicator of a word in the edition's stop list on every occurrence,
- the means of $\exp(-8s)$ and $\exp(-24s)$ for normalized word positions $s$, and the cosine and sine means for each angular frequency $\pi,2\pi,4\pi,8\pi$.

Keep the shared chapter lengths. Use all eligible chapters, including extremely short ones. Require an agreement check between the locations and the full term counts. Validate the public ledgers against the hydrated records on disk. Keep original words, dictionaries, learned weights and requests in the local cache or their original repositories. Report the total storage including data shared by methods. A deployment using a simpler method can omit any unused columns. A deployment serving a new chapter needs all the data it uses to open the book.

The fitting set includes exactly 128 books whose earlier study supplied training estimates for these controls. The fitting, validation and test data will be compiled before assessing the new rules. The published test performance of the earlier models on these books is known.

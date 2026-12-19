# Numerical calibration inputs

[Study](INFLUENCE.md) · [Calibration](INFLUENCE-FIT.md) · [Source attribution](ROLES-SOURCES.md)

The five numerical tree ensembles and one linear model in `output/influence` are corrections to the winner-trained first-stage score. They use 512 proposals per request, labels from the eight development titles and the numerical observations in the [feature specification](src/influence_features.py) and [word communication model](src/influence.py). See [the underlying sources and credits](ROLES-SOURCES.md) for NovelHopQA, the Project Gutenberg texts and the first-stage model. The pair scorer uses the [32M Ettin reranker](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1/tree/b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd) with a [local research adaptation](RACE-REVIEW.md). The linked model card identifies Apache 2.0.

Each tree file contains splits on numbered real-valued inputs and leaf values. The linear model contains feature means, scales and coefficients. They do not contain the input text, vocabulary, source references, individual request data or weights of the pair scorer. These models are experimental and have no formal privacy guarantee. The datasets and encoders are obtained separately. This project makes no grant of rights to those inputs.

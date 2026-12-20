"""Only packet and prompts enter the isolated comparison."""

from feed_reader import predict, setup


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()

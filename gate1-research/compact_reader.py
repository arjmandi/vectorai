"""Use the packed header with the same readout and checks as the long one."""

from compact_wire import decode
from sign_reader import predict as interpret
from sign_reader import setup


def predict(packet, questions, assets):
    return interpret(packet, questions, assets, decoder=decode)


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()

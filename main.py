from data_loader.base import Example
from src.nli.deberta import DeBERTa
from src.data_loader import ragtruth as rag_loader
from src.utils.text import SentenceSeparator


if __name__ == '__main__':
    # test runs
    #tests 1 & 2
    """
    loader = rag_loader.RAGTruthLoader()
    examples = loader.read_data('data/raw')
    linked_dataset = loader.join_files(examples)

    example = loader.convert_into_example(linked_dataset)[0]

    for sentence in SentenceSeparator().split(example.source_info):
        print(sentence)
    """

    # test 3
    pairs = [('The Eiffel Tower is in Paris.', 'The Eiffel Tower is in France.'),
             ('The Eiffel Tower was finished in 1889.', 'The Eiffel Tower was finished in 1925.'),
             ('The Eiffel Tower is in Paris.', 'The Eiffel Tower is painted brown.')]

    nli = DeBERTa()

    for pair, scores in zip(pairs, nli.get_scores(pairs)):
        print(pair[1], scores)

        # 2. More pairs than the batch size (8), so that they pass through 2 batches
        many_scores = nli.get_scores(pairs * 4)
        print(len(many_scores))

        # 3. A very long premise, so that the warning appears
        print(nli.get_scores([('The tower is tall. ' * 300, 'The tower is tall.')]))
from data_loader.base import Example
from src.data_loader import ragtruth as rag_loader
from src.utils.text import SentenceSeparator

# test runs
if __name__ == '__main__':
    loader = rag_loader.RAGTruthLoader()
    examples = loader.read_data('data/raw')
    linked_dataset = loader.join_files(examples)

    example = loader.convert_into_example(linked_dataset)[7000]

    for sentence in SentenceSeparator().split(example.source_info):
        print(sentence)


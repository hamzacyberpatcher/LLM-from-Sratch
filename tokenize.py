import re
import tiktoken

class SimpleTokenizer:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item for item in preprocessed if item.strip()]

        preprocessed = [item if item in self.str_to_int else "<|unk|>" for item in preprocessed]

        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)

        return text
    

if __name__ == "__main__":
    # with open('the-verdict.txt', 'r') as f:
    #     raw_text = f.read()

    # preprocessed = re.split(r'([,.?_!"()\']|--|\s)', raw_text)
    # preprocessed = [item for item in preprocessed if item.strip()]

    # all_words = sorted(set(preprocessed))
    # all_words.extend(["<|endoftext|>", "<|unk|>"])

    # vocab = {word:i for i, word in enumerate(all_words)}

    # print(f"vocab size: {len(vocab)}")

    # tokenizer = SimpleTokenizer(vocab)

    # text = """"It's the last he painted, you know," Mrs. Gisburn said with pardonable pride."""

    # ids = tokenizer.encode(text)

    # print(f"text ids: {ids}")

    # text = tokenizer.decode(ids)

    # print(f"actual text: {text}")

    tokenizer = tiktoken.get_encoding('gpt2')

    with open('the-verdict.txt', 'r') as f:
        raw_text = f.read()

    tokens = tokenizer.encode(raw_text)

    tokens = tokens[:20]

    print(len(tokens))

    for i in range(1, len(tokens)):
        context = tokens[:i]
        desired = tokens[i]

        print(f'{tokenizer.decode(context)} --> {tokenizer.decode([desired])}')




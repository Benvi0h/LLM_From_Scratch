from .file_manip import FileManip
import re
from typing import TypeVar 
from bidict import bidict
from pathlib import Path

FILE_PATH = Path(__file__).resolve().parent.parent / "docs" / "the_verdict.txt"
UNKNOWN_TOKEN = "<|unk|>" 

KT = TypeVar("KT")
VT = TypeVar("VT")

"""
Approx how bidirectional mapping is done.
class BidirectionalVocab(dict[_KT | _VT, _VT | _KT]):

    @override
    def __setitem__(self, key : _KT | _VT, value : _VT | _KT) -> None:
        if key in self:
            del self[key]

        if value in self:
            del self[value]

        dict.__setitem__(self, key, value)
        dict.__setitem__(self, value, key)

    def __del_item__(self, key : _KT | _VT) -> None:
        dict.__delitem__(self, self[key])
        dict.__delitem__(self, key)

    @override
    def __len__(self) -> int:
        return dict.__len__(self) // 2
"""
class TextManip:
    def __init__(self):
        self.vocabulary : bidict[str, int] = bidict()
        self.counter : int = 0
        self.additional_tokens : list[str] = []

    def split_text(self, text : str) -> list[str]:
        #split on commas, periods and whitespaces
        split = re.split(r'([,.:;?_!"()\']|--|\s)', text) 
        split = [item for item in split if item.strip()]
        return split 

    def get_token_id(self , word :str, vocab : bidict[str, int]) -> int:
        #counter based ID
        if word in vocab:
            return vocab[word]
        else:
            self.counter += 1
            return self.counter 

    def get_vocab(self, word_list : list[str]) -> bidict[str, int]:
        vocab : bidict[str, int] = bidict()

        for word in word_list:
            vocab[word] =  self.get_token_id(word = word, vocab = vocab)

        return vocab

    def add_vocab(self, additional_tokens : list[str]):
        if additional_tokens :
            for token in additional_tokens : 
                if token not in self.vocabulary:
                    self.counter += 1
                    self.vocabulary[token] = self.counter
                    self.additional_tokens.append(token)
                
        return 

    def build_vocab(self, vocab_path : str | None = None, additional_tokens : list[str] = []):
        path = vocab_path if vocab_path else FILE_PATH
        raw_text = FileManip.read_file(path)
        split_text = self.split_text(text = raw_text)
        
        self.vocabulary = self.get_vocab(split_text)
        self.add_vocab(additional_tokens)
        return self.vocabulary
    
    
    def tokenize(self, document : str):
        split_text = self.split_text(text = document)
        tokens : list[int] = []
        print(split_text[:10])

        for word in split_text:
            if word in self.vocabulary:
                tokens.append(self.vocabulary[word])
            else:
                tokens.append(self.vocabulary[UNKNOWN_TOKEN])

        return tokens 

    def encode(self, document : str) -> list[int]:
        encoded_tokens = self.tokenize(document)
        return encoded_tokens
        
    def decode(self, encoded_text : list[int]) -> list[str]:
        decoded_text : list[str] = []
        for vector in encoded_text:
            decoded_text.append(self.vocabulary.inverse[vector]) 
            
        return decoded_text
       

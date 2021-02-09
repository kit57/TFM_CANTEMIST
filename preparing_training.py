import unicodedata

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class Tokenisation(Dataset):

    def __init__(self, data, targets, tokenizer, max_len):
        self.data = data
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_vid = self.tokenizer.vocab["[PAD]"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        data = str(self.data[item])
        data = " ".join(data.split())
        target = self.targets

        encoding = self.tokenizer.encode_plus(
            data,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            pad_to_max_length=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        ids = encoding['input_ids']
        masks = encoding['attention_mask']
        token_type_ids = encoding['input_ids']

        true_seq_length = len(encoding['input_ids'][0])
        pad_size = self.max_len - true_seq_length
        pad_ids = torch.Tensor([self.pad_vid] * pad_size).long()
        ids = torch.cat((encoding['input_ids'][0], pad_ids))


        #         padding_len = self.max_len - len(ids)
        #         ids = ids + ([0] * padding_len)
        #         masks = ids + ([0] * padding_len)
        #         token_type_ids = token_type_ids + ([0] * padding_len)

        return {
            'text': data,
            'input_ids': ids.flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'targets': torch.tensor(target[item], dtype=torch.long)
        }


def dataLoader(df, tokenizer, max_len, batch_size):

    '''
    Loads data from dataset. Mind that columns should be named like text and labels.
    '''

    ds = Tokenisation(
    data=df['text'].to_numpy(),
    targets=df['label'].to_numpy(),
    tokenizer=tokenizer,
    max_len=max_len
    )
    return DataLoader(ds, batch_size=batch_size, num_workers=4)


class BERT_Arch(nn.Module):

    def __init__(self, bert):
        super(BERT_Arch, self).__init__()

        self.bert = bert
        # dropout layer
        self.dropout = nn.Dropout(0.15)
        # relu activation function
        self.relu = nn.ReLU()
        # dense layer 1
        self.fc1 = nn.Linear(768, 512)
        # dense layer 2 (Output layer)
        self.fc2 = nn.Linear(512, 2)
        # softmax activation function
        self.softmax = nn.LogSoftmax(dim=1)

    # define the forward pass
    def forward(self, sent_id, mask):
        # pass the inputs to the model
        _, cls_hs = self.bert(sent_id, attention_mask=mask)
        x = self.fc1(cls_hs)
        x = self.relu(x)
        x = self.dropout(x)
        # output layer
        x = self.fc2(x)
        # apply softmax activation
        x = self.softmax(x)

        return x

## Keras BERT Tokenizer

# Our aim is to use the same tokenizer the Keras BERT library applies before performing WordPiece sub-tokenization.
# For that reason, the next code is adapted from: https://github.com/CyberZHG/keras-bert/blob/master/keras_bert/tokenizer.py

def is_punctuation(char):
    code = ord(char)
    return 33 <= code <= 47 or \
        58 <= code <= 64 or \
        91 <= code <= 96 or \
        123 <= code <= 126 or \
        unicodedata.category(char).startswith('P')

def is_cjk_character(char):
        code = ord(char)
        return 0x4E00 <= code <= 0x9FFF or \
            0x3400 <= code <= 0x4DBF or \
            0x20000 <= code <= 0x2A6DF or \
            0x2A700 <= code <= 0x2B73F or \
            0x2B740 <= code <= 0x2B81F or \
            0x2B820 <= code <= 0x2CEAF or \
            0xF900 <= code <= 0xFAFF or \
            0x2F800 <= code <= 0x2FA1F

def is_space(char):
    return char == ' ' or char == '\n' or char == '\r' or char == '\t' or \
        unicodedata.category(char) == 'Zs'

def is_control(char):
    return unicodedata.category(char) in ('Cc', 'Cf')


# import transformers
# from transformers import AutoModel, BertTokenizerFast

# def import_BERT_tokenizer():
#
#     # import BERT-base pretrained model
#     bert = AutoModel.from_pretrained('bert-base-uncased')
#
#     # Load the BERT tokenizer
#     tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
#
#     # encode text
#     sent_id = tokenizer.batch_encode_plus(text, padding=True, return_token_type_ids=False)
#
#     # tokenize and encode sequences in the training set
#     tokens_train = tokenizer.batch_encode_plus(
#         train_text.tolist(),
#         max_length=max_seq_len,
#         pad_to_max_length=True,
#         truncation=True,
#         return_token_type_ids=False
#     )
#
#     # tokenize and encode sequences in the validation set
#     tokens_val = tokenizer.batch_encode_plus(
#         val_text.tolist(),
#         max_length=max_seq_len,
#         pad_to_max_length=True,
#         truncation=True,
#         return_token_type_ids=False
#     )
#
#     # tokenize and encode sequences in the test set
#     tokens_test = tokenizer.batch_encode_plus(
#         test_text.tolist(),
#         max_length=max_seq_len,
#         pad_to_max_length=True,
#         truncation=True,
#         return_token_type_ids=False
#     )
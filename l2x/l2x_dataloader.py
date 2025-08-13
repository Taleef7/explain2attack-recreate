import gzip
import os
import sys
import re
import random
import csv

import numpy as np
import io
# import torch

def clean_str(string, TREC=False):
    """
    Tokenization/string cleaning for all datasets except for SST.
    Every dataset is lower cased except for TREC
    """
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"n\'t", " n\'t", string)
    string = re.sub(r"\'re", " \'re", string)
    string = re.sub(r"\'d", " \'d", string)
    string = re.sub(r"\'ll", " \'ll", string)
    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", r" \( ", string)
    string = re.sub(r"\)", r" \) ", string)
    string = re.sub(r"\?", r" \? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip() if TREC else string.strip().lower()


def shuffle_csv_corpus_and_save(path, encoding='utf8'):
    data = []
    with io.open(path, encoding=encoding) as fin:
        for line in fin:
            data.append(line)

    random.shuffle(data)

    perm = list(range(len(data)))
    random.shuffle(perm)
    data = [data[i] for i in perm]
    # labels = [labels[i] for i in perm]

    new_file = path.replace('.csv', '_shuffled.csv')
    with io.open(new_file, 'w', encoding=encoding) as f:
        # writer = csv.writer(f)
        f.writelines(data)

    return data

def read_corpus(path, clean=True, MR=True, encoding='utf8', shuffle=False, lower=True, fix_labels=False, max_lines=-1, max_length=-1):
    data = []
    labels = []
    
    # Check if file is CSV format by examining extension and first line
    is_csv = path.endswith('.csv')
    
    if is_csv:
        # Use CSV module for proper parsing
        with open(path, 'r', encoding=encoding) as fin:
            csv_reader = csv.reader(fin)
            
            # Skip header if present
            first_row = next(csv_reader, None)
            if first_row and len(first_row) == 2:
                # Check if first row is header
                try:
                    int(first_row[1])  # Try to parse as label
                    # It's data, not header - process it
                    text, label = first_row[0], int(first_row[1])
                    if clean:
                        text = clean_str(text.strip()) if clean else text.strip()
                    if lower:
                        text = text.lower()
                    labels.append(label)
                    if max_length > 0:
                        text = " ".join((text.split())[:max_length])
                    data.append(text.split())
                except ValueError:
                    # It's a header, skip it
                    pass
            
            # Process remaining rows
            for row in csv_reader:
                if len(row) != 2:
                    continue
                try:
                    text, label = row[0], int(row[1])
                    if clean:
                        text = clean_str(text.strip()) if clean else text.strip()
                    if lower:
                        text = text.lower()
                    labels.append(label)
                    if max_length > 0:
                        text = " ".join((text.split())[:max_length])
                    data.append(text.split())
                    
                    if max_lines > 0 and len(data) >= max_lines:
                        break
                except ValueError:
                    continue
    else:
        # Original non-CSV parsing logic
        with io.open(path, encoding=encoding) as fin:
            curr_line = 0
            for line in fin:
                if MR:
                    label, sep, text = line.partition(' ')
                    try:
                        label = int(label) - 1 if fix_labels else int(label)
                    except ValueError:
                        continue
                else:
                    label, sep, text = line.partition(',')
                    try:
                        label = int(label) - 1
                    except ValueError:
                        continue
                        
                if clean:
                    text = clean_str(text.strip()) if clean else text.strip()
                if lower:
                    text = text.lower()
                labels.append(label)
                if max_length > 0:
                    text = " ".join((text.split())[:max_length])
                data.append(text.split())
                
                curr_line += 1
                if max_lines != -1 and curr_line >= max_lines:
                    break

    if shuffle:
        perm = list(range(len(data)))
        random.shuffle(perm)
        data = [data[i] for i in perm]
        labels = [labels[i] for i in perm]

    return data, labels


def read_MR(path, seed=1234):
    file_path = os.path.join(path, "rt-polarity.all")
    data, labels = read_corpus(file_path, encoding='latin-1')


def read_SUBJ(path, seed=1234):
    file_path = os.path.join(path, "subj.all")
    data, labels = read_corpus(file_path, encoding='latin-1')

def read_CR(path, seed=1234):
    file_path = os.path.join(path, "custrev.all")
    data, labels = read_corpus(file_path, encoding='latin-1')

def read_MPQA(path, seed=1234):
    file_path = os.path.join(path, "mpqa.all")
    data, labels = read_corpus(file_path, encoding='latin-1')

def read_TREC(path, seed=1234):
    train_path = os.path.join(path, 'train.txt')
    test_path = os.path.join(path, 'test.txt')

    data_train, labels_train = read_corpus(train_path, MR=False, encoding='latin-1')
    data_test, labels_test = read_corpus(test_path, MR=False, encoding='latin-1')

    train_x, train_y = data_train, labels_train
    test_x, test_y = data_test, labels_test

    return train_x, train_y, test_x, test_y

def read_SST(path, seed=1234):
    train_path = os.path.join(path, 'train.txt')
    dev_path = os.path.join(path, 'dev.txt')
    test_path = os.path.join(path, 'test.txt')

    data_train, labels_train = read_corpus(train_path, MR=False, encoding='latin-1')
    data_dev, labels_dev = read_corpus(dev_path, MR=False, encoding='latin-1')
    data_test, labels_test = read_corpus(test_path, MR=False, encoding='latin-1')

    train_x, train_y = data_train, labels_train
    valid_x, valid_y = data_dev, labels_dev
    test_x, test_y = data_test, labels_test

    return train_x, train_y, valid_x, valid_y, test_x, test_y

def cv_split(data, labels, nfold, test_id):
    assert test_id >= 0 and test_id < nfold
    train_fold, test_fold = [], []
    train_labels, test_labels = [], []
    for i in range(nfold):
        if i == test_id:
            test_fold += data[i]
            test_labels += labels[i]
        else:
            train_fold += data[i]
            train_labels += labels[i]
    return train_fold, train_labels, test_fold, test_labels

def cv_split2(data, labels, nfold, valid_id):
    assert valid_id >= 0 and valid_id < nfold
    train_fold, valid_fold = [], []
    train_labels, valid_labels = [], []
    for i in range(nfold):
        if i == valid_id:
            valid_fold += data[i]
            valid_labels += labels[i]
        else:
            train_fold += data[i]
            train_labels += labels[i]
    return train_fold, train_labels, valid_fold, valid_labels

def pad_or_trim(sequences, pad_token='<pad>', pad_left=False, max_length=-1):
    if max_length == -1:
        max_length = max(len(seq) for seq in sequences)
    new_sequences = []
    for seq in sequences:
        if len(seq) > max_length:
            new_sequences.append(seq[:max_length])
        else:
            new_seq = seq + [pad_token] * (max_length - len(seq))
            new_sequences.append(new_seq)
    return new_sequences


def create_one_batch(x, y, map2id, oov='<oov>', max_len=-1):
    if len(x) == 0:
        return [], []
        
    oov_id = map2id[oov]
    x = pad_or_trim(x, max_length=max_len)
    for i, seq in enumerate(x):
        x[i] = [map2id.get(w, oov_id) for w in seq]
    # x = np.array(x)
    if len(x) == 0:
        return [], []
    length = len(x[0])
    batch_size = len(x)
    # x = torch.LongTensor(x)
    # assert x.size(0) == length*batch_size
    # x.view(batch_size, length).t().contiguous().cuda(), torch.LongTensor(y).cuda()
    # return np.reshape(x, [batch_size, length]).T, y
    return x, y


def create_one_batch_x(x, map2id, oov='<oov>', max_len=-1):
    oov_id = map2id[oov]
    x = pad_or_trim(x, max_length=max_len)
    length = len(x[0])
    batch_size = len(x)
    x = [ map2id.get(w, oov_id) for seq in x for w in seq ]
    # x = torch.LongTensor(x)
    # assert x.size(0) == length*batch_size
    # x.view(batch_size, length).t().contiguous().cuda()
    return np.reshape(x, [batch_size, length]).T


# shuffle training examples and create mini-batches
def create_batches(x, y, batch_size=0, map2id=None, perm=None, sort=False, max_len=-1):
    if perm is None:
        perm = list(range(len(x)))
        if sort:
            perm = sorted(perm, key=lambda i: len(x[i]))

    sum_len = 0.0
    batches_x, batches_y = [], []
    size = batch_size
    nbatch = (len(perm)-1) // size + 1
    for i in range(nbatch):
        bx, by = create_one_batch(x[i*size:(i+1)*size], y[i*size:(i+1)*size], map2id, max_len=max_len) if size > 0 else create_one_batch(x, y, map2id, max_len=max_len)
        sum_len += len(by)
        batches_x.append(bx)
        batches_y.append(by)

    print("{} batches, avg sent len: {:.1f}".format(nbatch, sum_len/len(x)))
    return batches_x, batches_y


# shuffle training examples and create mini-batches
def create_batches_x(x, batch_size=0, map2id=None, perm=None, sort=False, max_len=-1):

    if perm is None:
        perm = list(range(len(x)))
        if sort:
            perm = sorted(perm, key=lambda i: len(x[i]))

    x = [x[i] for i in perm]

    sum_len = 0.0
    batches_x = []
    size = batch_size
    nbatch = (len(perm)-1) // size + 1
    for i in range(nbatch):
        bx = create_one_batch_x(x[i*size:(i+1)*size], map2id, max_len=max_len)
        sum_len += len(bx)
        batches_x.append(bx)

    print("{} batches, avg sent len: {:.1f}".format(nbatch, sum_len/len(x)))
    return batches_x


def load_embedding_npz(path):
    data = np.load(path)
    return [ str(w) for w in data['words'] ], data['vals']

def load_embedding_txt(path):
    file_open = gzip.open if path.endswith(".gz") else open
    words, vals = [], []
    with file_open(path, encoding='utf8') as fin:
        for line in fin:
            line = line.rstrip()
            if line:
                parts = line.split(' ')
                words.append(parts[0])
                vals.append(list(map(float, parts[1:])))
    return words, vals

def load_embedding(path):
    if path.endswith(".npz"):
        return load_embedding_npz(path)
    else:
        return load_embedding_txt(path)

# if __name__ == '__main__':
#     shuffle_csv_corpus_and_save('/home/mahmoudm/pb90_scratch/mahmoud/TextFooler-master/data/adversary_training_corpora/imdb/train_tok.csv')

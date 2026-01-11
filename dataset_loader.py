import pandas as pd

def load_dataset():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    data = pd.read_csv(url, sep='\t', names=['label', 'message'])
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    return data

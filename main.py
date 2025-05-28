# Please write your code for the best performing system here ...
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import numpy as np

import torch
from transformers import BertTokenizerFast
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import BertForSequenceClassification, Trainer, TrainingArguments

# Load the CSV file
df = pd.read_csv('/content/Hazards_LABELLED_TRAIN.csv')

# Show the first 5 rows
df.head()

# Combine title + text into a single field
df['full_text'] = df['title'].fillna('') + '. ' + df['text'].fillna('')

le = LabelEncoder()
df['hazard_encoded'] = le.fit_transform(df['hazard-type'])

# Save class names (optional but useful for later decoding)
class_names = le.classes_
num_classes = len(class_names)

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['full_text'].tolist(),
    df['hazard_encoded'].tolist(),
    test_size=0.2,
    stratify=df['hazard_encoded'],
    random_state=42
)

tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
#tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

# Tokenize and encode texts
train_encodings = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=256,    # 256 for bert-base-uncased, 512 for roberta-base
    return_tensors='pt'
)

test_encodings = tokenizer(
    test_texts,
    truncation=True,
    padding=True,
    max_length=256,   # 256 for bert-base-uncased, 512 for roberta-base
    return_tensors='pt'
)

class HazardDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    
# Create datasets
train_dataset = HazardDataset(train_encodings, train_labels)
test_dataset = HazardDataset(test_encodings, test_labels)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f'Using device: {device}')

model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=num_classes
)
model.to(device)

training_args = TrainingArguments(
    output_dir='./results',          # output directory
    num_train_epochs=5,              # total number of training epochs
    per_device_train_batch_size=32,  # batch size per device during training
    per_device_eval_batch_size=64,   # batch size for evaluation
    warmup_steps=500,                # number of warmup steps for learning rate scheduler
    weight_decay=0.01,               # strength of weight decay
    logging_dir='./logs',            # directory for storing logs
    logging_steps=10,
    evaluation_strategy="epoch",     # evaluate at end of each epoch
    save_strategy="epoch",           # save model after each epoch
    load_best_model_at_end=True,
)

from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted')
    return {
        'accuracy': acc,
        'f1': f1
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

trainer.train()


# Test Data

# Load the trained model and tokenizer
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer

checkpoint_path = "/content/results/checkpoint-1024"  # or your huggingface repo name
original_model_name = "bert-base-uncased"  # or whatever model you used

tokenizer = AutoTokenizer.from_pretrained(original_model_name)  # tokenizer from base model
model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)  # weights from checkpoint

from datasets import Dataset

# Load the unlabeled data
unlabeled_df = pd.read_csv("/content/Hazards_UNLABELLED_TEST.csv")

# Tokenize the dataset
def preprocess(example):
    return tokenizer(example["text"], truncation=True, padding=True)

dataset = Dataset.from_pandas(unlabeled_df)
tokenized_dataset = dataset.map(preprocess, batched=True)

# Initialize Trainer for prediction
trainer = Trainer(model=model, tokenizer=tokenizer)

# Get raw predictions (logits)
predictions = trainer.predict(tokenized_dataset)
logits = predictions.predictions

# Convert logits to predicted class indices
predicted_ids = logits.argmax(axis=-1)

# Convert class IDs to class names
unlabeled_df["predicted_label"] = [class_names[i] for i in predicted_ids]

# Save only 'id' and predicted label columns
output_df = unlabeled_df[["ID", "predicted_label"]]
output_df.to_csv("hazard_predictions_bert.csv", index=False)
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
from torch import nn
from torch.utils.data import Dataset

# gpu(Window)/mps(Mac)/cpu
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Mac OS")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Cuda OS")
else:
    device = torch.device("cpu")

def extract_ratings(df, custCount=10000, minRating=4.0):
    users = df["user_id"].value_counts().reset_index().iloc[:custCount, :]
    data = df[(df['user_id'].isin(users['user_id'])) & (df['rating'] >= minRating)]
    return data

class RatingsDataset(Dataset):
    def __init__(self, users, items, ratings):
        self.users = users
        self.items = items
        self.ratings = ratings
    def __len__(self):
        return len(self.users)
    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]

class MatrixFactorization(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim):
        super(MatrixFactorization, self).__init__()
        self.users_embedding = nn.Embedding(n_users, embedding_dim)
        self.items_embedding = nn.Embedding(n_items, embedding_dim)

        self.users_embedding.weight.data.uniform_(0, 0.05)
        self.items_embedding.weight.data.uniform_(0, 0.05)

    def forward(self, users, items):
        user_vector = self.users_embedding(users)
        item_vector = self.items_embedding(items)
        ratings = (user_vector * item_vector).sum(1)
        return ratings

def evaluate(model, test_data, device=device):
    pass



if __name__ == "__main__":
    pass
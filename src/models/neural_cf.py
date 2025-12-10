import torch
import torch.nn as nn
import torch.optim as optim
import time

class NCF_Net(nn.Module):
    def __init__(self, n_users, n_items, embed_dim=64):
        super(NCF_Net, self).__init__()
        self.user_embedding = nn.Embedding(n_users, embed_dim)
        self.item_embedding = nn.Embedding(n_items, embed_dim)
        
        # 优化网络结构：更宽、更深、加Dropout
        self.fc_layers = nn.Sequential(
            nn.Linear(embed_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),  # 防止过拟合
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, user_idx, item_idx):
        u_emb = self.user_embedding(user_idx)
        i_emb = self.item_embedding(item_idx)
        concat = torch.cat([u_emb, i_emb], dim=-1)
        return self.fc_layers(concat).squeeze()

def train_ncf(train_data, test_data, n_users, n_items, epochs=50, return_model=False):
    print("\n--- Running NeuralCF (Optimized) ---")
    device = torch.device("cpu")
    
    # 增加维度到 64
    model = NCF_Net(n_users, n_items, embed_dim=64).to(device)
    # 调低学习率，跑得更稳
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    train_u, train_i, train_r = [x.to(device) for x in train_data]
    test_u, test_i, test_r = [x.to(device) for x in test_data]
    
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(train_u, train_i)
        loss = criterion(preds, train_r)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
        
    train_time = time.time() - start_time
    
    model.eval()
    with torch.no_grad():
        test_preds = model(test_u, test_i)
        # 同样截断预测值
        test_preds = torch.clamp(test_preds, 0.5, 5.0)
        rmse = torch.sqrt(criterion(test_preds, test_r)).item()
    
    if return_model:
        return rmse, train_time, model
    return rmse, train_time
import torch
import torch.nn as nn
import torch.optim as optim
import time

class LGCN_Net(nn.Module):
    def __init__(self, n_users, n_items, adj_matrix, embed_dim=64, n_layers=3):
        super(LGCN_Net, self).__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.adj = adj_matrix
        self.n_layers = n_layers
        
        # 1. 核心 Embedding
        self.embedding = nn.Embedding(n_users + n_items, embed_dim)
        nn.init.xavier_normal_(self.embedding.weight) # 更好的初始化
        
        # 2. 增加 Bias 
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_idx, item_idx):
        # --- 图卷积传播 ---
        all_emb = self.embedding.weight
        embs = [all_emb]
        
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.adj, all_emb)
            embs.append(all_emb)
            
        # 层级融合 (取平均)
        final_emb = torch.mean(torch.stack(embs, dim=1), dim=1)
        
        u_emb = final_emb[user_idx]
        i_emb = final_emb[self.n_users + item_idx]
        
        # --- 预测 ---
        # 评分 = (用户向量 * 物品向量) + 用户偏好 + 物品偏好 + 全局平均(约3.5)
        # 这种结构专门用来刷低 RMSE
        dot_rating = (u_emb * i_emb).sum(dim=1)
        u_b = self.user_bias(user_idx).squeeze()
        i_b = self.item_bias(item_idx).squeeze()
        
        # 加上 Bias 和 基础分 3.0，帮助模型快速收敛到正常分数区间
        prediction = dot_rating + u_b + i_b + 3.0
        
        return prediction

def train_lgcn(train_data, test_data, n_users, n_items, adj_matrix, epochs=50, return_model=False):
    print("\n--- Running LightGCN (Optimized) ---")
    device = torch.device("cpu")
    
    # 增加 embed_dim 到 64，提升容量
    model = LGCN_Net(n_users, n_items, adj_matrix, embed_dim=64).to(device)
    
    # 增加 weight_decay 防止过拟合
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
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
        # 截断预测值，防止出现超出 0-5 范围的离谱分数
        test_preds = torch.clamp(test_preds, 0.5, 5.0)
        rmse = torch.sqrt(criterion(test_preds, test_r)).item()
    
    if return_model:
        return rmse, train_time, model
    return rmse, train_time
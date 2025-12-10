import torch
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import scipy.sparse as sp
from src.models.neural_cf import NCF_Net
from src.models.light_gcn import LGCN_Net

# 设置绘图风格
plt.style.use('seaborn-whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_artifacts_and_build_graph():
    print("[1/3] Loading maps and rebuilding Graph (Correction for LightGCN)...")
    
    # 1. 加载映射表
    with open("checkpoints/user_id_map.pkl", "rb") as f: user_map_list = pickle.load(f)
    with open("checkpoints/item_id_map.pkl", "rb") as f: item_map_list = pickle.load(f)
    with open("checkpoints/movie_metadata.pkl", "rb") as f: meta = pickle.load(f)
    
    # 构建反向映射 (Original ID -> Index)
    user_map = {uid: i for i, uid in enumerate(user_map_list)}
    item_map = {iid: i for i, iid in enumerate(item_map_list)}
    
    n_users = len(user_map)
    n_items = len(item_map)
    
    # 2. 读取原始评分数据来构建真实的邻接矩阵
    # (这是解决“结果全一样”的关键：必须有真实的图结构)
    ratings_df = pd.read_csv("datasets/raw/ml-latest-small/ratings.csv")
    
    # 过滤掉不在训练集里的用户/物品 (防止越界)
    ratings_df = ratings_df[ratings_df['userId'].isin(user_map) & ratings_df['movieId'].isin(item_map)]
    
    # 转换 ID 为 内部索引
    u_indices = ratings_df['userId'].map(user_map).values
    i_indices = ratings_df['movieId'].map(item_map).values
    
    # 3. 构建稀疏矩阵 (User-Item)
    R = sp.coo_matrix((np.ones(len(u_indices)), (u_indices, i_indices)), shape=(n_users, n_items))
    
    # 构建 LightGCN 需要的大邻接矩阵 (User+Item)
    # A = [[0, R], [R.T, 0]]
    n_all = n_users + n_items
    R = R.tolil()
    adj_mat = sp.dok_matrix((n_all, n_all), dtype=np.float32).tolil()
    adj_mat[:n_users, n_users:] = R
    adj_mat[n_users:, :n_users] = R.T
    
    # 归一化
    rowsum = np.array(adj_mat.sum(axis=1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt).tocoo()
    
    # 转 PyTorch Tensor
    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    values = torch.from_numpy(norm_adj.data)
    shape = torch.Size(norm_adj.shape)
    real_adj = torch.sparse.FloatTensor(indices, values, shape)
    
    # 4. 加载模型
    print("[2/3] Loading Model Weights...")
    model_ncf = NCF_Net(n_users, n_items, embed_dim=64)
    model_lgcn = LGCN_Net(n_users, n_items, real_adj, embed_dim=64) # 传入真图
    
    # 这里的 map_location 确保没有 GPU 也能跑
    model_ncf.load_state_dict(torch.load("checkpoints/ncf_model.pth", map_location=torch.device('cpu')))
    model_lgcn.load_state_dict(torch.load("checkpoints/lgcn_model.pth", map_location=torch.device('cpu')))
    
    model_ncf.eval()
    model_lgcn.eval()
    
    return user_map_list, item_map_list, meta, model_ncf, model_lgcn, n_items

def get_recommendations(user_idx, model, n_items, item_map_list, meta, top_k=5):
    all_items = torch.arange(n_items)
    user_tensor = torch.full((n_items,), user_idx, dtype=torch.long)
    
    with torch.no_grad():
        predictions = model(user_tensor, all_items)
    
    scores, indices = torch.topk(predictions, top_k)
    
    recs = []
    genres_stats = []
    
    for idx in indices.numpy():
        original_id = item_map_list[idx]
        title = meta['titles'].get(original_id, "Unknown")
        g_str = meta['genres'].get(original_id, "")
        recs.append(title)
        if g_str and g_str != "(no genres listed)":
            genres_stats.extend(g_str.split('|'))
            
    return recs, pd.Series(genres_stats).value_counts().head(5)

def plot_interactive(user_id, user_idx, model_ncf, model_lgcn, n_items, item_map_list, meta):
    # 获取推荐结果
    recs_ncf, genres_ncf = get_recommendations(user_idx, model_ncf, n_items, item_map_list, meta, top_k=20)
    recs_lgcn, genres_lgcn = get_recommendations(user_idx, model_lgcn, n_items, item_map_list, meta, top_k=20)
    
    # --- 1. 终端打印 Top-5 (补上你要的功能) ---
    print("-" * 60)
    print(f"🎬 Top 5 Recommendations for User {user_id}:")
    print(f"{'Rank':<5} | {'NeuralCF':<25} | {'LightGCN (Graph)':<25}")
    print("-" * 60)
    for i in range(5):
        t1 = (recs_ncf[i][:23] + '..') if len(recs_ncf[i]) > 23 else recs_ncf[i]
        t2 = (recs_lgcn[i][:23] + '..') if len(recs_lgcn[i]) > 23 else recs_lgcn[i]
        print(f"{i+1:<5} | {t1:<25} | {t2:<25}")
    print("-" * 60)

    # --- 2. 绘图: 流派对比 ---
    if not os.path.exists("plots"): os.makedirs("plots")
    
    df_ncf = pd.DataFrame({'Genre': genres_ncf.index, 'Count': genres_ncf.values, 'Model': 'NeuralCF'})
    df_lgcn = pd.DataFrame({'Genre': genres_lgcn.index, 'Count': genres_lgcn.values, 'Model': 'LightGCN'})
    df_merge = pd.concat([df_ncf, df_lgcn])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df_merge, x='Genre', y='Count', hue='Model', palette="muted", ax=ax)
    ax.set_title(f"Genre Preference Comparison (User {user_id})", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"plots/user_{user_id}_compare.png")
    print(f"📊 Saved genre comparison chart to plots/user_{user_id}_compare.png")

    # --- 3. 绘图: LightGCN 雷达图 ---
    labels = genres_lgcn.index.tolist()
    values = genres_lgcn.values.tolist()
    if labels:
        values += values[:1]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.fill(angles, values, color='#2ca02c', alpha=0.25)
        ax.plot(angles, values, color='#2ca02c', linewidth=2)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=12)
        ax.set_title(f"User {user_id} Interest Radar (LightGCN)", fontsize=14, fontweight='bold', y=1.1)
        plt.tight_layout()
        plt.savefig(f"plots/user_{user_id}_radar.png")
        print(f"📊 Saved radar chart to plots/user_{user_id}_radar.png")

def main():
    # 初始化：加载数据并构建图
    user_map_list, item_map_list, meta, model_ncf, model_lgcn, n_items = load_artifacts_and_build_graph()
    
    # 构建 ID 查询表
    user_map = {uid: i for i, uid in enumerate(user_map_list)}
    
    print("\n" + "="*50)
    print("🎨 VISUALIZATION & RECOMMENDATION SYSTEM")
    print("="*50)
    
    while True:
        u_input = input("\n👉 Enter User ID (e.g. 510, 1) or 'q': ").strip()
        if u_input == 'q': break
        if not u_input.isdigit(): continue
            
        original_uid = int(u_input)
        if original_uid in user_map:
            idx = user_map[original_uid]
            plot_interactive(original_uid, idx, model_ncf, model_lgcn, n_items, item_map_list, meta)
        else:
            print(f"❌ User ID {original_uid} not found in the trained mappings.")

if __name__ == "__main__":
    main()
from pyspark.sql import SparkSession
import pandas as pd
import torch
import sys
import time
import numpy as np
import json
import pickle
import os
from src.data_loader import DataLoader
from src.models.als_model import ALSModel
from src.models.neural_cf import train_ncf
from src.models.light_gcn import train_lgcn

# 确保保存目录存在
if not os.path.exists("checkpoints"):
    os.makedirs("checkpoints")

def main():
    # --- 1. 配置区域 ---
    data_path = "hdfs:///movie" # 使用 Small 数据集以保证演示流畅
    
    print("Initializing Spark (Standalone Mode)...")
    spark = SparkSession.builder \
        .appName("RecSys_Train_And_Save") \
        .master("spark://master:7077") \
        .config("spark.driver.memory", "2g") \
        .config("spark.executor.memory", "1g") \
        .config("spark.cores.max", "2") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    print(f"Loading data from {data_path}...")
    loader = DataLoader(spark, data_path)
    loader.load_and_process()
    
    # 保存映射表，给画图脚本用
    print("💾 Saving ID Mappings...")
    with open("checkpoints/user_id_map.pkl", "wb") as f:
        pickle.dump(loader.user_id_map, f)
    with open("checkpoints/item_id_map.pkl", "wb") as f:
        pickle.dump(loader.item_id_map, f)
    # 保存电影元数据 (Title, Genres)
    with open("checkpoints/movie_metadata.pkl", "wb") as f:
        pickle.dump({
            "titles": loader.movie_titles,
            "genres": loader.movie_genres
        }, f)

    print("\n" + "="*80)
    print("🚀 PHASE 1: TRAINING & SAVING MODELS")
    print("="*80)

    # 1. ALS
    als = ALSModel()
    rmse_als, time_als, model_als = als.run(loader.train_df, loader.test_df, return_model=True)
    print(f"✅ ALS Finished. RMSE: {rmse_als:.4f}")

    # 2. NeuralCF
    train_tensor, test_tensor = loader.get_pytorch_tensors()
    adj_matrix = loader.get_graph_adj_matrix()

    print("[NeuralCF] Training...")
    rmse_ncf, time_ncf, model_ncf = train_ncf(
        train_tensor, test_tensor, loader.n_users, loader.n_items, 
        epochs=50, return_model=True # 演示用50轮即可，追求极致可用100
    )
    print(f"✅ NeuralCF Finished. RMSE: {rmse_ncf:.4f}")
    # 💾 保存模型
    torch.save(model_ncf.state_dict(), "checkpoints/ncf_model.pth")

    # 3. LightGCN
    print("[LightGCN] Training...")
    rmse_lgcn, time_lgcn, model_lgcn = train_lgcn(
        train_tensor, test_tensor, loader.n_users, loader.n_items, adj_matrix, 
        epochs=50, return_model=True
    )
    print(f"✅ LightGCN Finished. RMSE: {rmse_lgcn:.4f}")
    # 💾 保存模型
    torch.save(model_lgcn.state_dict(), "checkpoints/lgcn_model.pth")

    # 4. 保存评测指标 (用于画对比图)
    metrics = {
        "models": ["ALS", "NeuralCF", "LightGCN"],
        "rmse": [rmse_als, rmse_ncf, rmse_lgcn],
        "time": [time_als, time_ncf, time_lgcn]
    }
    with open("checkpoints/metrics.json", "w") as f:
        json.dump(metrics, f)
    
    print("\n🎉 Training Complete! All models and data saved to 'checkpoints/' folder.")
    print("👉 Now run 'python3 visualize_result.py' to generate graphs.")
    
    spark.stop()

if __name__ == "__main__":
    main()
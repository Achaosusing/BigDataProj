# 基于 Spark 与图神经网络 (LightGCN) 的混合推荐系统

## 📖 项目简介
本项目构建了一个融合大数据处理与前沿深度学习技术的混合推荐系统。系统利用 **Spark** 强大的分布式能力处理海量交互数据，并结合 **PyTorch** 实现高精度的深度学习模型（NeuralCF 和 LightGCN）。

针对图神经网络在显式评分预测任务上的短板，本项目创新性地在 LightGCN 中引入了**偏差修正 (Bias Term)** 机制，显著提升了评分预测的准确性，超越了传统的 ALS 基准。

---

## 核心特性 (Key Features)

* **混合计算架构 (Hybrid Architecture)**: 
    * **Spark Standalone**: 负责大规模数据的 ETL、ID 映射与动态采样。
    * **PyTorch**: 负责高精度模型训练（NeuralCF, LightGCN）。
* **SOTA 算法优化**: 
    * 实现了 **LightGCN** 图卷积网络，并针对评分预测任务引入了 **User/Item Bias** 和 **Sigmoid Rescaling**，解决了原生 GCN 不擅长回归任务的问题。
* **多模型对比**: 集成了 Spark ALS (矩阵分解)、NeuralCF (深度学习)、LightGCN (图神经网络) 三大模型进行同台竞技。
* **全流程可视化**: 包含数据探索性分析 (EDA)、模型性能 Benchmark 图表、以及用户个性化画像雷达图。
* **交互式演示终端**: 提供 CLI 交互界面，支持实时输入 User ID 并生成推荐结果。

---

## 环境依赖 (Prerequisites)

* **OS**: Linux (CentOS/Ubuntu)
* **Python**: 3.6+
* **Java**: JDK 1.8
* **Hadoop**: 2.4.4 (HDFS 用于数据存储)
* **Spark**: 2.8.5 (Standalone模式)

---

## 项目结构 (File Structure)

```text
project1/
├── checkpoints/           # [自动生成] 存放训练好的模型权重(.pth)和映射表(.pkl)
├── datasets/              # 本地原始数据集 (MovieLens)
├── plots/                 # [自动生成] 存放可视化图表 (用于PPT展示)
├── src/
│   ├── data_loader.py     # 数据加载器：负责Spark读取、清洗、采样及Tensor转换
│   └── models/
│       ├── als_model.py   # Spark MLlib ALS 模型封装
│       ├── neural_cf.py   # NeuralCF (MLP) 深度学习模型定义
│       └── light_gcn.py   # LightGCN (Graph) 图神经网络模型定义 (含Bias优化)
├── main_benchmark.py      # 【主程序】模型训练、评估与保存
├── visualize_result.py    # 【可视化】加载模型、生成图表与交互式推荐
├── requirements.txt       # Python依赖库
└── README.md              # 项目说明文档
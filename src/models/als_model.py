from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
import time

class ALSModel:
    def __init__(self):
        # 显式使用 userIndex 和 itemIndex (这是 StringIndexer 生成的列)
        self.als = ALS(maxIter=5, regParam=0.1, 
                       userCol="userIndex", itemCol="itemIndex", ratingCol="rating",
                       coldStartStrategy="drop")

    # 修改 run 方法为：
    def run(self, train_df, test_df, return_model=False):
        print("\n--- Running Spark ALS ---")
        start_time = time.time()
        
        # 训练
        model = self.als.fit(train_df)
        train_time = time.time() - start_time
        
        # 预测
        predictions = model.transform(test_df)
        
        # 评估
        evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
        rmse = evaluator.evaluate(predictions)
        
        if return_model:
            return rmse, train_time, model
        return rmse, train_time
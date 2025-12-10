import torch
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer
from pyspark.sql.functions import col, collect_list, concat_ws

class DataLoader:
    def __init__(self, spark, dataset_path):
        self.spark = spark
        self.dataset_path = dataset_path 
        self.train_df = None
        self.test_df = None
        self.n_users = 0
        self.n_items = 0
        self.train_tensor = None
        self.test_tensor = None
        self.norm_adj = None
        
        # 映射表
        self.user_id_map = [] 
        self.item_id_map = [] 
        
        # 元数据
        self.movie_titles = {}   
        self.movie_genres = {}   
        self.movie_links = {}    
        self.movie_tags = {}     

    def load_and_process(self):
        print(f"[Data] Loading data from {self.dataset_path}...")
        
        # 1. 加载 CSV
        ratings_path = f"{self.dataset_path}/ratings.csv"
        movies_path = f"{self.dataset_path}/movies.csv"
        links_path = f"{self.dataset_path}/links.csv"
        tags_path = f"{self.dataset_path}/tags.csv"
        
        raw_ratings = self.spark.read.csv(ratings_path, header=True, inferSchema=True)
        raw_movies = self.spark.read.csv(movies_path, header=True, inferSchema=True)
        raw_links = self.spark.read.csv(links_path, header=True, inferSchema=True)
        raw_tags = self.spark.read.csv(tags_path, header=True, inferSchema=True)

        # 2. 预处理元数据
        print("[Data] Processing Metadata...")
        movies_pdf = raw_movies.toPandas()
        self.movie_titles = dict(zip(movies_pdf.movieId, movies_pdf.title))
        self.movie_genres = dict(zip(movies_pdf.movieId, movies_pdf.genres))
        
        links_pdf = raw_links.toPandas()
        self.movie_links = dict(zip(links_pdf.movieId, links_pdf.imdbId))
        
        # 聚合 Tags
        tags_agg = raw_tags.groupBy("movieId").agg(
            concat_ws("|", collect_list("tag")).alias("all_tags")
        ).toPandas()
        tags_agg['top_tags'] = tags_agg['all_tags'].apply(
            lambda x: ",".join(list(set(str(x).split("|")))[:3]) if x else ""
        )
        self.movie_tags = dict(zip(tags_agg.movieId, tags_agg.top_tags))

        # 3. 处理评分数据
        print("[Data] Processing Ratings...")
        
        user_indexer = StringIndexer(inputCol="userId", outputCol="userIndex")
        item_indexer = StringIndexer(inputCol="movieId", outputCol="itemIndex")
        
        indexer_model_u = user_indexer.fit(raw_ratings)
        df_indexed = indexer_model_u.transform(raw_ratings)
        
        indexer_model_i = item_indexer.fit(df_indexed)
        df_final = indexer_model_i.transform(df_indexed)
        
        self.user_id_map = [int(x) for x in indexer_model_u.labels]
        self.item_id_map = [int(x) for x in indexer_model_i.labels]

        df_final = df_final.select(
            col("userIndex").cast("int"),
            col("itemIndex").cast("int"),
            col("rating").cast("float")
        )

        self.n_users = len(self.user_id_map)
        self.n_items = len(self.item_id_map)
        print(f"[Data] Stats: {self.n_users} Users, {self.n_items} Items.")

        self.train_df, self.test_df = df_final.randomSplit([0.8, 0.2], seed=2023)
        self.train_df.cache()
        self.test_df.cache()

    def get_movie_details(self, item_index):
        if item_index >= len(self.item_id_map): return "Unknown", "Unknown", "", ""
        original_id = self.item_id_map[item_index]
        title = self.movie_titles.get(original_id, "Unknown Title")
        genre = self.movie_genres.get(original_id, "Unknown Genre")
        imdb_id = self.movie_links.get(original_id, None)
        link = f"https://www.imdb.com/title/tt{imdb_id}/" if imdb_id else "N/A"
        tags = self.movie_tags.get(original_id, "No Tags")
        return title, genre, link, tags

    def convert_user_id_to_index(self, original_user_id):
        try: return self.user_id_map.index(original_user_id)
        except ValueError: return None

    def get_pytorch_tensors(self):
        print("[Data] Converting to PyTorch Tensors...")
        train_pdf = self.train_df.toPandas()
        test_pdf = self.test_df.toPandas()
        def pdf_to_tensor(pdf):
            return (torch.LongTensor(pdf['userIndex'].values), 
                    torch.LongTensor(pdf['itemIndex'].values), 
                    torch.FloatTensor(pdf['rating'].values))
        self.train_tensor = pdf_to_tensor(train_pdf)
        self.test_tensor = pdf_to_tensor(test_pdf)
        return self.train_tensor, self.test_tensor

    def get_graph_adj_matrix(self):
        print("[Data] Building Graph Adjacency Matrix...")
        if self.norm_adj is not None: return self.norm_adj
        users = self.train_tensor[0].numpy()
        items = self.train_tensor[1].numpy()
        R = sp.coo_matrix((np.ones(len(users)), (users, items)), shape=(self.n_users, self.n_items))
        n_all = self.n_users + self.n_items
        R = R.tolil()
        adj_mat = sp.dok_matrix((n_all, n_all), dtype=np.float32).tolil()
        adj_mat[:self.n_users, self.n_users:] = R
        adj_mat[self.n_users:, :self.n_users] = R.T
        rowsum = np.array(adj_mat.sum(axis=1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt).tocoo()
        indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
        values = torch.from_numpy(norm_adj.data)
        shape = torch.Size(norm_adj.shape)
        self.norm_adj = torch.sparse.FloatTensor(indices, values, shape)
        return self.norm_adj
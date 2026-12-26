"""Dataset registry with official sources and metadata (Section 3.1.1).

The eight datasets used in the paper span short-video recommendation (KuaiRec, WeChat),
e-commerce (Taobao, IJCAI), social recommendation (Yelp, Ciao, Epinions) and movie
recommendation (MovieLens-20M).
"""

from __future__ import annotations

from typing import Dict

DATASETS: Dict[str, Dict[str, object]] = {
    "kuairec": {
        "domain": "short video",
        "url": "https://kuairec.com/",
        "paper": "KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems (CIKM 2022)",
        "raw_files": ["big_matrix.csv (or small_matrix.csv)"],
        "converter": "kuairec",
        "has_watch_time": True,
        "has_social": False,
        "modalities": ["view"],
        "metrics": ["HR@10", "NDCG@10", "HR@20", "NDCG@20", "MAE", "XAUC"],
    },
    "wechat": {
        "domain": "short video",
        "url": "https://algo.weixin.qq.com/",
        "paper": "WeChat short-video watch-time benchmark (see footnote 3 of the paper)",
        "raw_files": ["interactions csv with user_id, item_id, timestamp, watch_time"],
        "converter": "wechat",
        "has_watch_time": True,
        "has_social": False,
        "modalities": ["view"],
        "metrics": ["HR@10", "NDCG@10", "MAE", "XAUC"],
    },
    "taobao": {
        "domain": "e-commerce",
        "url": "https://tianchi.aliyun.com/dataset/649",
        "paper": "Alibaba UserBehavior dataset (also used by PBAT, MM 2023)",
        "raw_files": ["UserBehavior.csv"],
        "converter": "taobao",
        "has_watch_time": False,
        "has_social": False,
        "modalities": ["view", "favorite/cart", "purchase"],
        "metrics": ["HR@10", "NDCG@10"],
    },
    "ijcai": {
        "domain": "e-commerce",
        "url": "https://tianchi.aliyun.com/dataset/42",
        "paper": "IJCAI-15 repeat-buyer / interaction dataset (see footnote 5 of the paper)",
        "raw_files": ["interactions csv with user_id, item_id, timestamp"],
        "converter": "ijcai",
        "has_watch_time": False,
        "has_social": False,
        "modalities": ["view"],
        "metrics": ["HR@10", "NDCG@10"],
    },
    "yelp": {
        "domain": "social / local business",
        "url": "https://business.yelp.com/data/resources/open-dataset/",
        "paper": "Yelp Open Dataset (see footnote 1 of the paper)",
        "raw_files": ["review.json", "user.json", "business.json"],
        "converter": "yelp",
        "has_watch_time": False,
        "has_social": True,
        "modalities": ["review"],
        "metrics": ["Recall@20", "NDCG@20"],
    },
    "ciao": {
        "domain": "social",
        "url": "https://service.tib.eu/ldmservice/dataset/ciao",
        "paper": "Ciao rating + trust dataset (see footnote 2 of the paper)",
        "raw_files": ["ratings csv", "trust csv"],
        "converter": "ciao",
        "has_watch_time": False,
        "has_social": True,
        "modalities": ["rating"],
        "metrics": ["Recall@20", "NDCG@20"],
    },
    "epinions": {
        "domain": "social",
        "url": "https://www.kaggle.com/datasets/masoud3/epinions-trust-network",
        "paper": "Epinions trust network dataset (see footnote 6 of the paper)",
        "raw_files": ["ratings csv", "trust csv"],
        "converter": "epinions",
        "has_watch_time": False,
        "has_social": True,
        "modalities": ["rating"],
        "metrics": ["Recall@20", "NDCG@20"],
    },
    "ml20m": {
        "domain": "movie",
        "url": "https://grouplens.org/datasets/movielens/20m/",
        "paper": "MovieLens-20M (see footnote 4 of the paper)",
        "raw_files": ["ratings.csv", "movies.csv"],
        "converter": "ml20m",
        "has_watch_time": False,
        "has_social": False,
        "modalities": ["rating"],
        "metrics": ["Recall@20", "NDCG@20"],
    },
}

# Convenience aliases accepted on the command line.
ALIASES = {
    "ml-20m": "ml20m",
    "movielens": "ml20m",
    "movielens-20m": "ml20m",
    "kuai": "kuairec",
    "ijcai15": "ijcai",
}


def canonical_name(name: str) -> str:
    name = name.lower().strip()
    return ALIASES.get(name, name)


def get_dataset_info(name: str) -> Dict[str, object]:
    name = canonical_name(name)
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(DATASETS)}")
    return {"name": name, **DATASETS[name]}

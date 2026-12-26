# Datasets

ST-SDERec is evaluated on eight public datasets covering short-video, e-commerce, social and movie recommendation. All datasets are split temporally (leave-last-out: the last interaction of each user is used for testing, the second-to-last for validation, and all earlier interactions for training) to prevent future information leakage.

| Dataset | Domain | Official source | Raw files expected in `data/raw/<dataset>/` | Watch time | Social graph |
|---|---|---|---|---|---|
| KuaiRec | Short video | <https://kuairec.com/> | `big_matrix.csv` (or `small_matrix.csv`) with `user_id,item_id,watch_ratio,timestamp` | Yes (`watch_ratio`) | No (implicit optional) |
| WeChat | Short video | <https://algo.weixin.qq.com/> | `interactions.csv` with `user_id,item_id,timestamp,watch_time` | Yes | No |
| Taobao | E-commerce | <https://tianchi.aliyun.com/dataset/649> | `UserBehavior.csv` with `user_id,item_id,category_id,behavior_type,timestamp` | No | No |
| IJCAI | E-commerce | <https://tianchi.aliyun.com/dataset/42> | `interactions.csv` with `user_id,item_id,timestamp` | No | Implicit (optional) |
| Yelp | Social / business | <https://business.yelp.com/data/resources/open-dataset/> | `review.json`, `user.json`, `business.json` | No | Yes (`friends`) |
| Ciao | Social | <https://service.tib.eu/ldmservice/dataset/ciao> | `ratings.csv`, `trust.csv` | No | Yes (`trust`) |
| Epinions | Social | <https://www.kaggle.com/datasets/masoud3/epinions-trust-network> | `ratings.csv`, `trust.csv` | No | Yes (`trust`) |
| MovieLens-20M | Movie | <https://grouplens.org/datasets/movielens/20m/> | `ratings.csv`, `movies.csv` | No | Implicit (optional) |

The links above correspond to the footnotes of Section 3.1.1 in the paper. Some sources (Yelp, WeChat, Taobao, Tianchi IJCAI) require accepting a license or logging in before downloading; place the extracted files under `data/raw/<dataset>/`.

## Unified format

Running the preprocessing script converts every dataset into two files under `data/processed/`:

* `<dataset>.npz`
  * `user_ids` (`int64`, remapped to `0..U-1`)
  * `item_ids` (`int64`, remapped to `0..I-1`)
  * `timestamps` (`float64`, Unix seconds, sorted by user then time)
  * `modalities` (`int8`; `0=view/click`, `1=favorite/cart`, `2=purchase`, `3=share`)
  * `weights` (`float32`; rating/confidence when available)
  * `watch_time` (`float32`; `-1` when the dataset has no duration signal)
  * `item_categories` (`int64`; explicit categories when available, otherwise macro clusters from item co-occurrence SVD + k-means)
  * `social_edges` (`int64 [2, E]`, optional; explicit trust/friendship edges, or an implicit top-k user similarity graph when `--build_implicit_social` is set)
* `<dataset>.meta.json` with statistics and the source URL.

## Preprocessing commands

```bash
# Short video (KuaiRec, with watch time)
python -m st_sderec.data.preprocess --dataset kuairec --raw_dir data/raw/kuairec --out_dir data/processed

# E-commerce multi-behavior (Taobao)
python -m st_sderec.data.preprocess --dataset taobao --raw_dir data/raw/taobao --out_dir data/processed

# Social datasets (explicit trust / friendship edges)
python -m st_sderec.data.preprocess --dataset yelp     --raw_dir data/raw/yelp     --out_dir data/processed
python -m st_sderec.data.preprocess --dataset ciao     --raw_dir data/raw/ciao     --out_dir data/processed
python -m st_sderec.data.preprocess --dataset epinions --raw_dir data/raw/epinions --out_dir data/processed

# Datasets without explicit social networks: build implicit relation graphs
python -m st_sderec.data.preprocess --dataset ml20m --raw_dir data/raw/ml20m --out_dir data/processed \
    --build_implicit_social --num_item_clusters 32
python -m st_sderec.data.preprocess --dataset ijcai --raw_dir data/raw/ijcai --out_dir data/processed \
    --build_implicit_social --num_item_clusters 32

# WeChat short-video dataset (generic converter, see table above for expected columns)
python -m st_sderec.data.preprocess --dataset wechat --raw_dir data/raw/wechat --out_dir data/processed
```

## Synthetic data for smoke tests

```bash
python -m st_sderec.data.synthetic --out_dir data/processed --name synthetic \
    --num_users 64 --num_items 120 --seq_len 12
```

This writes `data/processed/synthetic.npz` and `synthetic.meta.json` with the same schema, which lets you verify the full training / evaluation / inference pipeline on CPU in seconds.

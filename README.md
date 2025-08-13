# Explain2Attack
Implementation for the paper: ["Explain2Attack: Text Adversarial Attacks via Cross-Domain Interpretability"](https://arxiv.org/abs/2010.06812), In 25th International Conference on Pattern Recognition (ICPR 2020).

## Prerequisites:
* Pytorch >= 0.4
* Tensorflow >= 1.0 
* Numpy
* Python >= 3.6

## How to use

* Run the following code to install the **esim** package:

 ```
cd ESIM
python setup.py install
cd ..
```
* Please follow `download_instructions.txt` inside subfolders to download missing data files.
* (Optional) Run the following code to pre-compute the cosine similarity scores between word pairs based on the [counter-fitting word embeddings](https://github.com/nmrksic/counter-fitting).

```
python comp_cos_sim_mat.py [PATH_TO_COUNTER_FITTING_WORD_EMBEDDINGS]
```

* Run the following code to generate the adversaries for text classification:

```
python attack_classification.py
```

Example to reproduce IMDB results:
```
python attack_classification.py --l2x_train_data_size 25000 --l2x_train_data_path data/amazon_movies_20K/train_tok.csv --l2x_test_data_size 25000 --l2x_test_data_path data/amazon_movies_20K/test_tok.csv --l2x_max_seq_length 256 --l2x_k_words 20 --l2x_bert_tokenize no --attack_data_size 25000 --data_format_label_fst yes --attack_data_path data/imdb/test_tok.csv --word_rank_method l2x --target_model wordLSTM --target_model_path classifiers/lstm/imdb_trim_len_256_0 --word_embeddings_path data/embeddings/glove.6B/glove.6B.200d.txt --attack_max_seq_length 256 --batch_size 32 --counter_fitting_embeddings_path counter-fitting/word_vectors/counter-fitted-vectors.txt --counter_fitting_cos_sim_path ./cos_sim_counter_fitting.npy --USE_cache_path ./tf_cache --l2x_remove_stop_words yes --rank_only no --l2x_rseed 10086 --sim_score_threshold 0.7 --outdir_postfix scores_len_max_attack_len
```

This code is based on the source code for the paper: [Jin, Di, et al. "Is BERT Really Robust? Natural Language Attack on Text Classification and Entailment." arXiv preprint arXiv:1907.11932 (2019)](https://github.com/jind11/TextFooler).

To cite this work, please use
```
@misc{hossam2020explain2attack,
      title={{Explain2Attack: Text Adversarial Attacks via Cross-Domain Interpretability}}, 
      author={Mahmoud Hossam and Trung Le and He Zhao and Dinh Phung},
      year={2020},
      Booktitle={25th International Conference on Pattern Recognition, (ICPR)}
}
```

## Cross-Domain HF targets quickstart (Explain2Attack)

This repo includes an extended cross-domain attack demo using HuggingFace targets and a stronger surrogate.

* Targets: RoBERTa/DeBERTa (sequence classification), BART (zero-shot), GPT‑Neo proxy
* Surrogate: HF encoder embeddings (roberta-base) + Logistic Regression (batched + AMP)
* Performance: batched queries, optional AMP on CUDA, simple prediction cache, optional ANN prefilter

Quickstart example (evaluate 10 samples against RoBERTa):

1) Ensure Python 3.9+ and install requirements (GPU optional)
2) Run the cross-domain demo:

      python cross_domain_explain2attack.py --samples 10 --target_kind hf-seqcls --target_model_id roberta-base --surrogate_kind hf-embed --surrogate_seed 512 --batch_size_target 64 --batch_size_surrogate 256 --prefilter_topk 50

Flags of interest:

* --target_kind: tf-keras | hf-seqcls | hf-zeroshot | hf-gptneo | mock
* --target_model_id: HuggingFace model id (e.g., roberta-base)
* --surrogate_kind: hf-embed | tfidf | none
* --surrogate_seed: number of target-labeled seed points to fit the surrogate
* --antonym_top_k: number of antonym candidates per word before filtering
* --prefilter_topk: candidate cap before surrogate/target scoring (default 50)
* --batch_size_target / --batch_size_surrogate: batching for speed
* --ann_backend: none | faiss | annoy (optional prefilter index over counter-fitted vectors)
* --amp: enable mixed precision for HF models on CUDA
* --no_limits: remove caps on word changes and query counts (can be slow)

Notes:

* Counter-fitted embeddings required for full attack are under counter-fitting/word_vectors (see download_instructions.txt). If missing, some demos may fall back to mock data.
* ANN backends are optional. For Windows, prefer Annoy (pip install annoy). On Colab, faiss-gpu is recommended. If neither is present, the code defaults to a linear scan.

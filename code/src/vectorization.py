
import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix


def count_vectorize(documents, vocabulary):
    # Associer chaque mot à sa colonne
    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    rows, cols, values = [], [], []

    for i, document in enumerate(documents):
        for word, count in Counter(document).items():
            if word in word_to_index:
                rows.append(i)
                cols.append(word_to_index[word])
                values.append(count)

    return csr_matrix(
        (values, (rows, cols)),
        shape=(len(documents), len(vocabulary)),
        dtype="int64"
    )


def fit_idf(documents, vocabulary):
    """
    Calculer IDF uniquement à partir des documents Train.
    """

    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    n_documents = len(documents)
    n_features = len(vocabulary)

    df = np.zeros(n_features)

    for document in documents:
        for word in set(document):
            if word in word_to_index:
                df[word_to_index[word]] += 1

    idf = np.log(
        (1 + n_documents) / (1 + df)
    ) + 1

    return idf


def tf_idf_transform(documents, vocabulary, idf):
    """
    Transformer les documents en matrice TF-IDF
    en utilisant les valeurs IDF déjà calculées.
    """

    word_to_index = {
        word: i for i, word in enumerate(vocabulary)
    }

    n_documents = len(documents)
    n_features = len(vocabulary)

    rows, cols, values = [], [], []

    for i, document in enumerate(documents):
        counts = Counter(document)

        for word, count in counts.items():
            if word in word_to_index:
                j = word_to_index[word]

                tf_idf = count * idf[j]

                rows.append(i)
                cols.append(j)
                values.append(tf_idf)

    return csr_matrix(
        (values, (rows, cols)),
        shape=(n_documents, n_features),
        dtype=float
    )


def run_experiment(ngram_range, vocab_cap, min_df, weight_type, Xtr_tok, Xte_tok, ytr, yte):
    """
    Exécute une expérience factorielle complète : génération de n-grammes,
    sélection de vocabulaire plafonné, vectorisation (BoW ou TF-IDF),
    entraînement MNB et calcul des métriques de coût et de performance.
    """
    import time
    from sklearn.metrics import accuracy_score, f1_score
    from preprocessing import get_ngrams, document_frequency
    from naive_bayes import fit as nb_fit, predict as nb_predict

    t_start = time.time()

    # 1. Génération des n-grammes
    Xtr_ng = [get_ngrams(t, ngram_range) for t in Xtr_tok]
    Xte_ng = [get_ngrams(t, ngram_range) for t in Xte_tok]

    # 2. Filtrage et Vocabulaire (Train only)
    df_dict = document_frequency(Xtr_ng)
    eligible = [w for w, count in df_dict.items() if count >= min_df]
    eligible_sorted = sorted(eligible, key=lambda x: df_dict[x], reverse=True)
    v = sorted(eligible_sorted[:vocab_cap])

    # 3. Vectorisation
    if weight_type == 'BoW':
        Xtr = count_vectorize(Xtr_ng, v)
        Xte = count_vectorize(Xte_ng, v)
    else:
        idf_ = fit_idf(Xtr_ng, v)
        Xtr = tf_idf_transform(Xtr_ng, v, idf_)
        Xte = tf_idf_transform(Xte_ng, v, idf_)

    # 4. Mesures de coût et parcimonie
    nnz = Xtr.nnz
    storage_kb = (nnz * 12 + Xtr.shape[0] * 4) / 1024

    # 5. Entraînement MNB
    t_train_0 = time.time()
    c, p, l = nb_fit(Xtr, ytr)
    t_train = time.time() - t_train_0

    t_pred_0 = time.time()
    yp = nb_predict(Xte, c, p, l)
    t_pred = time.time() - t_pred_0

    acc = accuracy_score(yte, yp)
    f1 = f1_score(yte, yp, average='macro')

    return {
        'ngrams': f"{ngram_range}",
        'cap': vocab_cap,
        'min_df': min_df,
        'weight': weight_type,
        'vocab_size': len(v),
        'nnz': nnz,
        'mem_kb': round(storage_kb, 1),
        'time_fit': round(t_train, 3),
        'time_pred': round(t_pred, 3),
        'accuracy': round(acc, 4),
        'f1_macro': round(f1, 4)
    }


import numpy as np
from munkres import Munkres
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics import normalized_mutual_info_score as nmi_score
from sklearn import metrics


def cluster_acc(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    y_true = y_true - np.min(y_true)
    y_pred = y_pred - np.min(y_pred)

    true_labels = list(set(y_true))
    pred_labels = list(set(y_pred))
    if len(true_labels) != len(pred_labels):
        raise ValueError(
            "The number of predicted clusters does not match the number of true classes: "
            f"{len(pred_labels)} vs {len(true_labels)}."
        )

    cost = np.zeros((len(true_labels), len(pred_labels)), dtype=int)
    for i, true_label in enumerate(true_labels):
        true_index = np.where(y_true == true_label)[0]
        for j, pred_label in enumerate(pred_labels):
            cost[i, j] = np.sum(y_pred[true_index] == pred_label)

    indexes = Munkres().compute(cost.__neg__().tolist())
    new_predict = np.zeros(len(y_pred), dtype=int)
    for i, true_label in enumerate(true_labels):
        pred_label = pred_labels[indexes[i][1]]
        new_predict[y_pred == pred_label] = true_label

    acc = metrics.accuracy_score(y_true, new_predict)
    f1_macro = metrics.f1_score(y_true, new_predict, average="macro")
    return acc, f1_macro


def eva(y_true, y_pred, epoch=0):
    acc, f1 = cluster_acc(y_true, y_pred)
    nmi = nmi_score(y_true, y_pred, average_method="arithmetic")
    ari = ari_score(y_true, y_pred)
    print(
        f"{epoch}: acc {acc:.4f}, nmi {nmi:.4f}, ari {ari:.4f}, f1 {f1:.4f}"
    )
    return {"acc": acc, "nmi": nmi, "ari": ari, "f1": f1}

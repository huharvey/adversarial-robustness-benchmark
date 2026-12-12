"""Paired transfer statistics from archived, source-only FGSM evaluations."""

import math

from src.datasets import csv_text
from src.utils import write_artifacts

ROLES = ("cnn", "transformer")
PROTOCOLS = {"source_crop": ROLES, "fixed_cnn": ("cnn", "cnn"),
             "fixed_transformer": ("transformer", "transformer")}


def paired_records(rows, samples, levels):
    """Require every crop, direction and budget, including the unperturbed control."""
    labels = {s.sample_id: s.label for s in samples}
    clean, predictions = {}, {}
    for row in rows:
        sid, crop, src, dst = (row[field] for field in ("sample_id", "crop", "source", "target"))
        k = int(row["epsilon_255"])
        key = crop, src, k, sid
        if (crop not in ROLES or {src, dst} != set(ROLES) or k not in levels
                or sid not in labels or labels[sid] != int(row["label"]) or key in predictions):
            raise ValueError(f"Unexpected or duplicate transfer record: {key}")
        linf, l2 = float(row["linf"]), float(row["l2"])
        if not 0 <= linf <= k / 255 + 1e-6 or not math.isfinite(l2) or l2 < linf:
            raise ValueError(f"Invalid transfer distance: {key}")
        pair = int(row["source_pred"]), int(row["target_pred"])
        baseline = int(row["source_clean"]), int(row["target_clean"])
        if (any(not 0 <= p < 1000 for p in pair + baseline)
                or (k == 0 and (linf or l2 or pair != baseline))):
            raise ValueError(f"Invalid transfer prediction: {key}")
        for role, pred in zip((src, dst), baseline):
            if clean.setdefault((crop, role, sid), pred) != pred:
                raise ValueError(f"Clean prediction changed: {key}")
        predictions[key] = pair

    if len(predictions) != len(labels) * len(levels) * 4:
        raise ValueError("Incomplete paired transfer results")
    if any(clean[role, role, sid] != y for sid, y in labels.items() for role in ROLES):
        raise ValueError("A model misclassified its own frozen clean crop")
    excluded = [dict(sample_id=sid, label=labels[sid], crop=crop, model=role, prediction=pred)
                for (crop, role, sid), pred in clean.items() if pred != labels[sid]]
    rejected = {row["sample_id"] for row in excluded}
    eligible = {sid: y for sid, y in labels.items() if sid not in rejected}
    if not eligible:
        raise ValueError("No common clean-correct samples")
    return predictions, eligible, excluded


def summarize(predictions, eligible, levels):
    """Use a common denominator for all matrix cells and a separate conditional rate."""
    n = len(eligible)
    matrices, details = [], []
    for protocol, crops in PROTOCOLS.items():
        for k in levels:
            row = dict(protocol=protocol, epsilon_255=k, n=n)
            transfers = []
            for crop, src, dst in zip(crops, ROLES, ROLES[::-1]):
                white, transfer = set(), set()
                same_wrong = 0
                for sid, y in eligible.items():
                    a, b = predictions[crop, src, k, sid]
                    if a != y:
                        white.add(sid)
                    if b != y:
                        transfer.add(sid)
                    same_wrong += a == b != y
                joint = len(white & transfer)
                details.append(dict(
                    protocol=protocol, epsilon_255=k, source=src, target=dst, n=n,
                    whitebox_hits=len(white), transfer_hits=len(transfer), joint_hits=joint,
                    same_wrong_hits=same_wrong, conditional_asr=joint / len(white) if white else None,
                ))
                for scorer in ROLES:
                    row[f"{src}_to_{scorer}"] = len(white if scorer == src else transfer) / n
                transfers.append(transfer)
            forward, reverse = transfers
            row.update(cnn_to_transformer_only=len(forward - reverse),
                       transformer_to_cnn_only=len(reverse - forward),
                       both_directions=len(forward & reverse),
                       reverse_minus_forward_pp=100 * (len(reverse) - len(forward)) / n)
            matrices.append(row)
    return matrices, details


def report(rows, samples, levels, tables, figures):
    from src.transfer_plot import transfer_figure

    predictions, eligible, excluded = paired_records(rows, samples, levels)
    matrices, details = summarize(predictions, eligible, levels)
    outputs = {
        tables / "stage5_exclusions.csv": csv_text(
            ("sample_id", "label", "crop", "model", "prediction"),
            (row.values() for row in excluded)).encode(),
        figures / "stage5_transfer.png": transfer_figure(matrices, details),
    }
    for name, data in (("matrix", matrices), ("directions", details)):
        outputs[tables / f"stage5_{name}.csv"] = csv_text(
            data[0], (row.values() for row in data)).encode()
    write_artifacts(outputs)
    print(f"{len(predictions)} validated rows, {len(eligible)}/{len(samples)} common clean-correct IDs")
    for row in details:
        if row["protocol"] == "source_crop":
            print(f"k={row['epsilon_255']:2} {row['source']} -> {row['target']}: "
                  f"{row['transfer_hits']}/{row['n']}, conditional "
                  f"{row['joint_hits']}/{row['whitebox_hits']}")

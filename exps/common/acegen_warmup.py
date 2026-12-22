"""Supervised NLL warm-start helper for ACEGEN models.

Lightly fine-tunes the pretrained ACEGEN actor/prior checkpoint on the
benchmark's positive-scoring initial compounds (with randomized SMILES
augmentation) and registers the resulting checkpoint in ``acegen.models.models``
so all six ACEGEN RL algorithms (REINVENT, AHC, REINFORCE, PPO, PPOD, A2C)
start from the exact same warm-started prior/policy without modifying the
external ``acegen-open`` repository.
"""

from __future__ import annotations

import logging
import pathlib
import random
from copy import deepcopy

log = logging.getLogger(__name__)


def _augment_smiles(
    smiles_list: list[str],
    n_augment: int,
    seed: int,
) -> list[str]:
    """Return canonical SMILES plus up to ``n_augment`` randomized variants each."""
    from rdkit import Chem

    rng = random.Random(seed)
    augmented: list[str] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            augmented.append(smi)
            continue
        # Strip stereochemistry since ACEGEN's ChEMBL GRU vocabulary is non-isomeric
        base_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        augmented.append(base_smi)
        if n_augment <= 0:
            continue
        seen = {base_smi}
        # Draw randomized SMILES variants using deterministic atom permutations
        for _ in range(n_augment * 3):
            if len(seen) >= n_augment + 1:
                break
            try:
                atom_order = list(range(mol.GetNumAtoms()))
                rng.shuffle(atom_order)
                renum = Chem.RenumberAtoms(mol, atom_order)
                rand_smi = Chem.MolToSmiles(renum, canonical=False, isomericSmiles=False)
                if rand_smi and rand_smi not in seen:
                    seen.add(rand_smi)
                    augmented.append(rand_smi)
            except Exception:
                break
    return augmented


def warmstart_acegen_model(
    base_model_name: str,
    warmup_compounds: list[tuple[str, float]],
    output_dir: pathlib.Path,
    benchmark: str,
    epochs: int = 5,
    lr: float = 1e-4,
    n_augment: int = 5,
    seed: int = 0,
    max_grad_norm: float = 1.0,
) -> str:
    """Warm-start an ACEGEN model checkpoint on ``warmup_compounds``.

    Returns the model name registered in ``acegen.models.models`` (or
    ``base_model_name`` unchanged if warm-start is skipped or no compounds
    can be encoded in the model vocabulary).
    """
    if not warmup_compounds or epochs <= 0:
        return base_model_name

    import numpy as np
    import torch
    from acegen.data.smiles_dataset import SMILESDataset
    from acegen.models import adapt_state_dict, models, register_model
    from acegen.vocabulary import Vocabulary

    if base_model_name not in models:
        raise ValueError(f"Base ACEGEN model '{base_model_name}' not found in acegen.models.models")

    (create_actor, create_critic, create_shared, voc_path, ckpt_path, tokenizer) = models[
        base_model_name
    ]
    vocabulary = Vocabulary.load(voc_path, tokenizer=tokenizer)

    smiles_list = [smi for smi, _ in warmup_compounds]
    augmented = _augment_smiles(smiles_list, n_augment=n_augment, seed=seed)

    encoded_seqs: list[torch.Tensor] = []
    skipped = 0
    for smi in augmented:
        try:
            enc = vocabulary.encode(smi)
        except KeyError:
            skipped += 1
            continue
        if enc is not None and len(enc) > 1:
            encoded_seqs.append(torch.tensor(enc, dtype=torch.int64))
        else:
            skipped += 1

    if not encoded_seqs:
        log.warning(
            "ACEGEN warm-start skipped for %s: 0/%d augmented SMILES encodable in vocabulary.",
            benchmark,
            len(augmented),
        )
        return base_model_name

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    actor_training, _ = create_actor(vocabulary_size=len(vocabulary))
    actor_training.load_state_dict(
        adapt_state_dict(deepcopy(ckpt), actor_training.state_dict())
    )
    actor_training = actor_training.to(device)
    actor_training.train()

    optimizer = torch.optim.Adam(actor_training.parameters(), lr=lr)
    rng = random.Random(seed)
    batch_size = min(len(encoded_seqs), 32)

    first_loss = None
    last_loss = None
    for epoch in range(1, epochs + 1):
        indices = list(range(len(encoded_seqs)))
        rng.shuffle(indices)
        epoch_losses = []
        for start in range(0, len(indices), batch_size):
            batch_seqs = [encoded_seqs[i] for i in indices[start : start + batch_size]]
            batch_td = SMILESDataset.collate_fn(batch_seqs).to(device)
            target = batch_td.get("action")
            mask = batch_td.get("mask")
            dist = actor_training.get_dist(batch_td)
            loss = (-dist.log_prob(target) * mask).sum(-1).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_training.parameters(), max_grad_norm)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        mean_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    warmup_ckpt = output_dir / f"warmup_{base_model_name}_{benchmark}_s{seed}.ckpt"
    torch.save(actor_training.state_dict(), warmup_ckpt)

    warmup_model_name = f"{base_model_name}_warmup_{benchmark}_s{seed}"
    register_model(
        warmup_model_name,
        (create_actor, create_critic, create_shared, voc_path, warmup_ckpt, tokenizer),
    )

    log.info(
        "ACEGEN warm-start complete for %s: %d compounds (%d encoded seqs, %d skipped), "
        "%d epochs @ lr=%.1e, NLL %.3f -> %.3f, saved %s",
        benchmark,
        len(warmup_compounds),
        len(encoded_seqs),
        skipped,
        epochs,
        lr,
        first_loss if first_loss is not None else float("nan"),
        last_loss if last_loss is not None else float("nan"),
        warmup_ckpt,
    )
    return warmup_model_name

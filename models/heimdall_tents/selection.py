"""Choose the earliest strict minimum, treating the untouched head as epoch zero."""

import math
from copy import deepcopy


def select_head(head, epochs, train_epoch, validate):
    base_loss = best_loss = validate()
    if not math.isfinite(base_loss):
        raise ValueError("Nonfinite base validation loss")
    selected_epoch = 0
    best_state = deepcopy(head.state_dict())
    train_losses = []
    val_losses = []
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch()
        val_loss = validate()
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError("Nonfinite epoch loss")
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            selected_epoch = epoch
            best_state = deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return {
        "checkpoint_selection": "minimum_mean_masked_validation_loss",
        "selected_epoch": selected_epoch,
        "base_val_loss": base_loss,
        "best_val_loss": best_loss,
        "losses": train_losses,
        "val_losses": val_losses,
    }

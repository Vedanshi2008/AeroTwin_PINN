from pathlib import Path

source = Path("/mnt/data/Pasted text(20261215-154605).txt")
text = source.read_text(encoding="utf-8")

old_signature = """def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_loss,
):"""

new_signature = """def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_loss,
    final_training_loss=None,
):"""

old_entry = """        "best_smoothed_loss": best_loss,
        "alpha": ALPHA,"""

new_entry = """        "best_smoothed_loss": best_loss,
        "final_training_loss": final_training_loss,
        "alpha": ALPHA,"""

old_final_call = """    save_checkpoint(
        FINAL_CHECKPOINT,
        model,
        optimizer,
        len(history),
        best_smoothed_loss,
    )"""

new_final_call = """    save_checkpoint(
        FINAL_CHECKPOINT,
        model,
        optimizer,
        len(history),
        best_smoothed_loss,
        final_training_loss=history[-1]["total_loss"] if history else None,
    )"""

for label, old in [
    ("function signature", old_signature),
    ("checkpoint metadata entry", old_entry),
    ("final checkpoint call", old_final_call),
]:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected exactly one match for {label}, found {count}")

text = text.replace(old_signature, new_signature)
text = text.replace(old_entry, new_entry)
text = text.replace(old_final_call, new_final_call)

output = Path("/mnt/data/train_day1_updated.py")
output.write_text(text, encoding="utf-8")

print(f"Updated file created: {output.name}")
print(f"File size: {output.stat().st_size:,} bytes")
print("\nUpdated checkpoint function:")
start = text.index("# 7. CHECKPOINT SAVING")
end = text.index("# 8. TRAINING FUNCTION")
print(text[start:end].strip())
print("\nUpdated final checkpoint call:")
start = text.index("# 11. SAVE FINAL CHECKPOINT")
end = text.index("# 12. LOAD BEST TRAINING CHECKPOINT")
print(text[start:end].strip())

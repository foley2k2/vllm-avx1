import huggingface_hub
print('hf_hub version:', huggingface_hub.__version__)
import huggingface_hub.errors as e
print('has IncompleteSnapshotError:', hasattr(e, 'IncompleteSnapshotError'))
print('has LocalEntryNotFoundError:', hasattr(e, 'LocalEntryNotFoundError'))
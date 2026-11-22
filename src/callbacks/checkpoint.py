from pathlib import Path

from pytorch_lightning.callbacks import ModelCheckpoint


class ResumeModelCheckpoint(ModelCheckpoint):
    """Keep the validation selection history when resuming into a new log version."""

    def load_state_dict(self, state_dict):
        restored = dict(state_dict)
        best = restored.get('best_model_path')
        if best and not Path(best).is_file():
            raise FileNotFoundError(
                f'The previous best checkpoint is missing: {best}. '
                'Resume with the original run artifacts, including its best checkpoint.'
            )
        # Lightning otherwise resets the selection score when dirpath changes.
        # Keep original file references so previous artifacts remain intact;
        # Lightning does not delete local checkpoints outside the new dirpath.
        restored['dirpath'] = self.dirpath
        super().load_state_dict(restored)

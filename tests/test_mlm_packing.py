from types import SimpleNamespace

from kotopa.training.mlm import (
    _StagedMlmTrainerMixin,
    _mapped_dataset_path,
    _pack_token_rows,
    _resolve_resume_checkpoint,
)
from scripts.prepare_mapped_datasets import saved_dataset_is_complete


def test_mlm_packing_staging_and_external_cache_contract(tmp_path):
    packed = list(
        _pack_token_rows(
            [{"input_ids": [1, 2]}, {"input_ids": [3]}, {"input_ids": list(range(4, 11))}],
            max_length=6,
            cls_token_id=101,
            sep_token_id=102,
        )
    )

    assert [row["input_ids"] for row in packed] == [
        [101, 1, 2, 102, 3, 102],
        [101, 4, 5, 6, 7, 102],
        [101, 8, 9, 10, 102],
    ]

    class RecordingTrainer:
        def __init__(self, *args, **kwargs):
            self.args = SimpleNamespace(
                auto_find_batch_size=False,
                train_batch_size=64,
            )

        def create_scheduler(self, num_training_steps, optimizer=None):
            return num_training_steps

        def _inner_training_loop(self, batch_size=None, *args, **kwargs):
            return batch_size

    class StagedTrainer(_StagedMlmTrainerMixin, RecordingTrainer):
        pass

    trainer = StagedTrainer(scheduler_num_training_steps=100_000)

    assert trainer.create_scheduler(num_training_steps=90_000) == 100_000
    assert trainer._inner_training_loop(batch_size=256) == 64

    path = _mapped_dataset_path(
        tmp_path,
        output_dir="unused",
        name="b3-32k",
        tokenizer_path="artifacts/tokenizers/b3-32k",
        cache_suffix="packed-seq512",
    )

    assert path == tmp_path / "b3-32k-packed-seq512"
    assert not saved_dataset_is_complete(path)

    output_dir = tmp_path / "run"
    earlier_checkpoint = output_dir / "checkpoint-80000"
    completed_checkpoint = output_dir / "checkpoint-90000"
    earlier_checkpoint.mkdir(parents=True)
    completed_checkpoint.mkdir()
    (earlier_checkpoint / "trainer_state.json").write_text('{"global_step": 80000}')
    # Folder names can be stale after a manual copy or rename.  The Trainer
    # state, not the folder name, determines whether work remains.
    (completed_checkpoint / "trainer_state.json").write_text('{"global_step": 100000}')

    assert _resolve_resume_checkpoint(output_dir, None) == (completed_checkpoint, 100000)
    assert _resolve_resume_checkpoint(output_dir, earlier_checkpoint) == (
        earlier_checkpoint,
        80000,
    )

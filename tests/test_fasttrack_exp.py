from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_FILE = PROJECT_ROOT / "exps/example/fasttrack/yolox_s.py"


def load_exp_class():
    spec = spec_from_file_location("fasttrack_yolox_s", EXP_FILE)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.Exp


def test_fasttrack_experiment_contract():
    exp = load_exp_class()()

    assert exp.num_classes == 9
    assert Path(exp.data_dir) == PROJECT_ROOT / "data/fasttrack"
    assert exp.train_ann == "train.json"
    assert exp.val_ann == "val.json"
    assert exp.input_size == (608, 1088)
    assert exp.test_size == (608, 1088)
    assert exp.seed == 42
    assert 1 <= exp.data_num_workers <= 8
    assert exp.max_epoch == 10
    assert exp.no_aug_epochs == 2


def test_training_wrapper_uses_bounded_single_gpu_defaults():
    script = (PROJECT_ROOT / "scripts/train_fasttrack.sh").read_text()

    assert "--devices 1" in script
    assert "--batch-size 32" in script
    assert ".venv/bin/python -m tools.train" in script
    assert "exps/example/fasttrack/yolox_s.py" in script
    assert "scripts/fasttracker_container.sh" in script


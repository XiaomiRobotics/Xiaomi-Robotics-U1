from xr_u1.train.trainer import TrainConfig


def test_overrides_parse_exponent_floats(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("model: m\ndata: d\noutput_dir: o\nmin_lr: 1e-7\nbetas: [0.9, 95e-2]\n")
    cfg = TrainConfig.load(str(cfg_path), ["lr=5e-6", "steps=100", "distill.temperature=2e0"])
    assert cfg.lr == 5e-6 and isinstance(cfg.lr, float)
    assert cfg.min_lr == 1e-7
    assert cfg.betas == (0.9, 0.95)
    assert cfg.steps == 100 and isinstance(cfg.steps, int)
    assert cfg.distill.temperature == 2.0

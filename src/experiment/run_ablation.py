"""run ablation experiments."""


def run_ablation(configs_dict, model_fn, dataloader, output_dir="outputs"):
    from src.experiment.runner import ExperimentRunner
    results = {}
    for name, cfg in configs_dict.items():
        runner = ExperimentRunner(cfg, output_dir)
        model = model_fn(cfg)
        runner.run(model, dataloader, name=name)
        results[name] = runner.results
    return results

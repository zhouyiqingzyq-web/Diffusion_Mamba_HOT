"""Print the exact optimizer parameter manifest before a training log starts."""

import argparse
import contextlib
import io
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()

    # The real training process prints its own model-loading messages. Keep
    # this preflight's import warnings and repeated messages out of the header.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from lib.config.vipt.config import cfg, update_config_from_file
        from lib.models.vipt import build_viptrack
        from lib.train.base_functions import get_optimizer_scheduler

        config_path = os.path.join('experiments', 'vipt', args.config + '.yaml')
        update_config_from_file(config_path)
        model = build_viptrack(cfg, training=True)
        optimizer, _ = get_optimizer_scheduler(model, cfg)

    groups = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for parameter in group['params']:
            key = id(parameter)
            if key in groups:
                raise ValueError('An optimizer parameter appears in multiple groups')
            groups[key] = (group_index, group)

    trainable = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    selected = {id(parameter) for _, parameter in trainable}
    if selected != set(groups):
        raise ValueError('The optimizer parameters differ from requires_grad=True parameters')

    print('=== TRAINABLE PARAMETER MANIFEST ===', flush=True)
    print(f'config={args.config}.yaml', flush=True)
    print('name | shape | parameter_count | optimizer_group | base_lr | start_lr', flush=True)
    for name, parameter in trainable:
        group_index, group = groups[id(parameter)]
        print(f'{name} | {tuple(parameter.shape)} | {parameter.numel()} | '
              f'{group_index} | {group.get("initial_lr", group["lr"]):.8g} | '
              f'{group["lr"]:.8g}', flush=True)
    for group_index, group in enumerate(optimizer.param_groups):
        count = sum(parameter.numel() for parameter in group['params'])
        print(f'optimizer_group_{group_index}_parameters={count}', flush=True)
    print(f'trainable_tensors={len(trainable)}', flush=True)
    print(f'trainable_parameters={sum(parameter.numel() for _, parameter in trainable)}',
          flush=True)
    print(f'frozen_parameters={sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)}',
          flush=True)
    print('=== END TRAINABLE PARAMETER MANIFEST ===', flush=True)


if __name__ == '__main__':
    main()

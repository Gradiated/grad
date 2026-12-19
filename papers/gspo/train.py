import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


class SequenceLoss(grad.losses.CustomLoss):
    """Clip the geometric mean importance ratio once per sampled answer."""

    def compute(self, data, out):
        import torch

        terms = []
        for i, datum in enumerate(data):
            mask = out.mask(i).bool()
            lp = out.logprobs[i][mask]
            old = torch.as_tensor(datum.sampling_logprobs)[mask]
            advantage = torch.as_tensor(datum.advantages)[mask].mean()
            ratio = (lp - old).mean().exp()
            terms.append(
                -torch.minimum(
                    ratio * advantage, ratio.clamp(1 - 3e-4, 1 + 4e-4) * advantage
                )
            )
        return torch.stack(terms).mean()


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, SequenceLoss() if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective, updates_per_batch=2)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)

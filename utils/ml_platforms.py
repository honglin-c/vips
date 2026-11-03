import os
import glob
from pathlib import Path

class MLPlatform:
    def __init__(self, *args, **kwargs):
        save_dir = kwargs.get('save_dir', 'unnamed_path/unnamed_experiment')
        self.path, file = os.path.split(save_dir)
        self.name = kwargs.get('name', file)
        pass
    
    def watch_model(self, *args, **kwargs):
        pass

    def report_scalar(self, name, value, iteration, group_name=None):
        pass

    def report_media(self, title, series, iteration, local_path):
        pass

    def report_args(self, args, name):
        pass

    def close(self):
        pass


class ClearmlPlatform(MLPlatform):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from clearml import Task
        path, name = os.path.split(kwargs.get('save_dir', 'unnamed_path/unnamed_experiment'))
        self.task = Task.init(project_name='some_project',
                              task_name=name)
        self.logger = self.task.get_logger()

    def report_scalar(self, name, value, iteration, group_name):
        self.logger.report_scalar(title=group_name, series=name, iteration=iteration, value=value)

    def report_media(self, title, series, iteration, local_path):
        self.logger.report_media(title=title, series=series, iteration=iteration, local_path=local_path)

    def report_args(self, args, name):
        self.task.connect(args, name=name)

    def close(self):
        self.task.close()


class TensorboardPlatform(MLPlatform):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=kwargs.get('save_dir', 'unnamed_path/unnamed_experiment'))

    def report_scalar(self, name, value, iteration, group_name=None):
        self.writer.add_scalar(f'{group_name}/{name}', value, iteration)

    def close(self):
        self.writer.close()


class NoPlatform(MLPlatform):
    def __init__(self, *args, **kwargs):
        pass

class WandBPlatform(MLPlatform):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import wandb
        self.wandb = wandb
        # Credentials and target are taken from the usual WandB environment
        # variables: WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT (and optionally
        # WANDB_BASE_URL for self-hosted servers).
        wandb.login(host=os.getenv("WANDB_BASE_URL"), key=os.getenv("WANDB_API_KEY"))
        project = kwargs.get('project', os.getenv('WANDB_PROJECT', 'vips'))
        entity = kwargs.get('entity', os.getenv('WANDB_ENTITY', None))
        config = kwargs.get('config', None)

        # Refuse to start if a run with the same name is already running.
        try:
            api = wandb.Api()
            path = f'{entity}/{project}' if entity else project
            for run in api.runs(path=path):
                if run.name == self.name and run.state == 'running':
                    raise Exception(f'Experiment with name {self.name} is already running')
        except Exception as e:  # project may not exist yet
            if 'already running' in str(e):
                raise
            print(f'[WandBPlatform] Could not query existing runs ({e}); continuing.')

        # Fresh run id, no resume
        rid = wandb.util.generate_id()
        wandb.init(project=project, entity=entity, name=self.name,
                id=rid, resume="never", save_code=True, config=config, reinit=True)

    def report_scalar(self, name, value, iteration, group_name=None):
        self.wandb.log({name: value}, step=iteration)

    def report_media(self, title, series, iteration, local_path):
        files = glob.glob(f'{local_path}/*.mp4')
    #     self.wandb.log({series: [self.wandb.Video(file, format='mp4', fps=20) for file in files]}, step=iteration)
        for file in files:
            self.wandb.log({f"{series}/{Path(file).stem}": self.wandb.Video(file, fps=20, format="mp4")},
                step=iteration)
    
    def report_images(self, title, series, iteration, local_path, per_image=False):
        exts = ('.png', '.jpg', '.jpeg', '.webp', '.gif')
        files = [f for f in sorted(glob.glob(f"{local_path}/*")) if f.lower().endswith(exts)]
        if not files:
            return
        if per_image:
            for f in files:
                self.wandb.log({f"{series}/{Path(f).stem}": self.wandb.Image(f)}, step=iteration)
        else:
            self.wandb.log({series: [self.wandb.Image(f) for f in files]}, step=iteration)

    def report_args(self, args, name):
        self.wandb.config.update(args, allow_val_change=True) # use allow_val_change ONLY if you want to change existing args (e.g., overwrite)

    def watch_model(self, *args, **kwargs):
        self.wandb.watch(args, kwargs)

    def close(self):
       self.wandb.finish()
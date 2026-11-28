import torch
import trainer
from Utils.trainer_factory import Val_Functions

class Model_Test():
    def __init__(self, model, parameter_path:str):
        if torch.cuda.is_available():
            if parameter_path.endswith('.pth'):
                model.load_state_dict(torch.load(parameter_path))
                self.model = model.to(device='cuda')
            elif parameter_path.endswith('.tar'):
                model.load_state_dict(torch.load(parameter_path)['state_dict'])
                self.model = model.to(device='cuda')
        else:
            if parameter_path.endswith('.pth'):
                self.model = model.load_state_dict(torch.load(parameter_path, map_location=torch.device('cpu')))
            elif parameter_path.endswith('.tar'):
                self.model = model.load_state_dict(torch.load(parameter_path, map_location=torch.device('cpu'))['state_dict'])

        self.model.eval()

    def general_evaluate(self, dataset, dataloader, sample_interval=8, set='test', use_num_worker=True):
        dl = trainer.dataloader_parser(dataloader, dataset, {set:('test',set)}, num_workers_for_test=8 if use_num_worker else 0, pin_memory_for_test=use_num_worker)
        return Val_Functions.val_img_pure(self.model, dl[set], sample_interval=sample_interval)







from Utils.model_saving import VM_Model_Saver, VM_empty_Saver
import sys
import trainer
import wandb
import os

def main():
    run = wandb.init(project='SR', reinit=True, config={  "dataset": sys.argv[1],})
    config = run.config
    t = trainer.trainer_parser(config['dataset'], wandb)

    # If you just want to see results, use VM_empty_Saver. If you want to save best trained model, use VM_Model_Saver.
    t.train(VM_empty_Saver)
    run.finish()

if __name__ == '__main__':
    # os.environ["WANDB_MODE"]="offline"
    main()

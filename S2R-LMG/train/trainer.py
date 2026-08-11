from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from model.s2r_lmg import S2R_LMG


def initialize_trainer(config):
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = S2R_LMG(config=config, dataset=train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)
    return trainer, train_data, valid_data, test_data


def train_and_evaluate(trainer, train_data, valid_data, test_data):
    trainer.fit(train_data, valid_data)
    return trainer.evaluate(test_data)

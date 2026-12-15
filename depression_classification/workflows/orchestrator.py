from depression_classification.workflows.evaluation import main as evaluate
from depression_classification.workflows.prediction import main as predict
from depression_classification.workflows.training import main as train_and_tune


def main():
    train_and_tune()
    evaluate()
    predict()


if __name__ == '__main__':
    main()

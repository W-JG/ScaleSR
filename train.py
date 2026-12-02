import argparse

from scalesr.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/scalesr_train.yaml")
    parser.add_argument("--resume", action="store_true")
    args, overrides = parser.parse_known_args()
    config = load_config(args.config, overrides)
    from scalesr.trainer import train

    train(config, args.resume)


if __name__ == "__main__":
    main()

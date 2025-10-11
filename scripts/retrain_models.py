from generate_training_data import synth, train

if __name__ == "__main__":
    df = synth(n=8000, seed=123)
    train(df)

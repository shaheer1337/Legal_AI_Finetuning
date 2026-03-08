from datasets import load_dataset

def prepare_dataset():

    dataset = load_dataset("Trelis/touch-rugby-comprehensive-qa")

    print(dataset)
    print(dataset["train"][0])

    return dataset

if __name__ == "__main__":
    prepare_dataset()
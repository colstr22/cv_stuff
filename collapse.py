import gensim.models

# Path to the downloaded model file
model_path = './GoogleNews-vectors-negative300.bin'

# Load the model using KeyedVectors
# KeyedVectors is used when you only need the vectors and not the full model for further training
try:
    model = gensim.models.KeyedVectors.load_word2vec_format(model_path, binary=True)
    print("Model loaded successfully!")
    vector = model['computer']
    print(f"Vector for 'computer' shape: {vector.shape}")
except MemoryError:
    print("Memory error: The model is large (~3.35GB in memory) and requires a 64-bit Python environment and sufficient RAM (at least 8-16GB recommended).")
except Exception as e:
    print(f"An error occurred: {e}")
    

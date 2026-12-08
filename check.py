from sentence_transformers import SentenceTransformer  # Import SentenceTransformer to load and run pretrained embedding models
from sklearn.metrics.pairwise import cosine_similarity  # Import cosine_similarity to compute similarity between two vectors

model_name = "BAAI/bge-small-en-v1.5"  # Specify the Hugging Face model ID for BAAI's small English BGE v1.5 model
model = SentenceTransformer(model_name)  # Download (if needed) and load the pretrained embedding model into memory

sentences = [  # Create a list of three sentences to encode and compare
    "The cat sat on the mat.",  # Sentence 1: describes a cat sitting on a mat
    "A kitten was resting on the rug.",  # Sentence 2: similar meaning to sentence 1, using different words
    "The stock market crashed today.",  # Sentence 3: unrelated topic about financial news
]  # Close the list of input sentences

embeddings = model.encode(sentences, normalize_embeddings=True)  # Encode the 3 sentences into L2-normalized embedding vectors

sim_1_2 = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]  # Compute cosine similarity between sentence 1 and sentence 2
sim_1_3 = cosine_similarity([embeddings[0]], [embeddings[2]])[0][0]  # Compute cosine similarity between sentence 1 and sentence 3

print(f"Cosine similarity (pair 1-2, similar):   {sim_1_2:.4f}")  # Print the similarity score for pair 1-2 (similar sentences)
print(f"Cosine similarity (pair 1-3, unrelated): {sim_1_3:.4f}")  # Print the similarity score for pair 1-3 (unrelated sentences)

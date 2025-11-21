import numpy as np
from attention import scaled_dot_product_attention

def demo():
    print("Scaled Dot-Product Attention Demo")
    
    # Define dimensions
    batch_size = 1
    seq_len = 3
    d_k = 4
    d_v = 4
    
    # Create sample Q, K, V matrices with random but fixed seed for reproducibility
    np.random.seed(42)
    
    Q = np.random.rand(batch_size, seq_len, d_k)
    K = np.random.rand(batch_size, seq_len, d_k)
    V = np.random.rand(batch_size, seq_len, d_v)
    
    print(f"Query (Q) shape: {Q.shape}")
    print(f"Key (K) shape: {K.shape}")
    print(f"Value (V) shape: {V.shape}")
    
    print("\nCalculate Attention without mask...")
    output, weights = scaled_dot_product_attention(Q, K, V)
    
    print("\nOutput shape:", output.shape)
    print("Output values:\n", output)
    print("\nAttention Weights shape:", weights.shape)
    print("Attention Weights:\n", weights)
    
    # Verify the weights sum to 1 along the last dimension
    print("\nSum of weights along last dimension (should be close to 1):")
    print(np.sum(weights, axis=-1))
    
    print("\nDemo with Mask")
    # Mask shape: (batch_size, seq_len_q, seq_len_k)
    mask = np.ones((batch_size, seq_len, seq_len))
    # Let's mask the attention from the first query to the last key
    mask[0, 0, 2] = 0 
    
    print("Mask:\n", mask)
    
    output_masked, weights_masked = scaled_dot_product_attention(Q, K, V, mask=mask)
    
    print("\nMasked Attention Weights:\n", weights_masked)
    print("Note that for the first query (row 0), the weight for the last key (col 2) should be 0.")

if __name__ == "__main__":
    demo()

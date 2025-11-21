import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Computes the Scaled Dot-Product Attention.

    Args:
        Q (numpy.ndarray): Queries matrix of shape (..., seq_len_q, d_k).
        K (numpy.ndarray): Keys matrix of shape (..., seq_len_k, d_k).
        V (numpy.ndarray): Values matrix of shape (..., seq_len_v, d_v).
        mask (numpy.ndarray, optional): Mask tensor to filter out specific positions.
                                        Shape broadcastable to (..., seq_len_q, seq_len_k).
                                        Elements with 1 indicate keep, 0 indicate mask out.

    Returns:
        output (numpy.ndarray): The weighted sum of values. Shape (..., seq_len_q, d_v).
        attention_weights (numpy.ndarray): The attention weights. Shape (..., seq_len_q, seq_len_k).
    """
    
    d_k = Q.shape[-1]
    
    # 1. Compute raw attention scores: MatMul(Q, K.T)
    # Transpose the last two dimensions of K for matrix multiplication
    scores = np.matmul(Q, K.swapaxes(-2, -1))
    
    # 2. Scale by sqrt(d_k)
    scores = scores / np.sqrt(d_k)
    
    # 3. Apply mask (optional)
    if mask is not None:
        # If mask is 0, set masked positions to a large negative number so softmax becomes 0.
        # This also works when mask is boolean if we check for equality of 0 to False.
        scores = np.where(mask == 0, -1e9, scores)
    
    # 4. Apply Softmax along the last dimension (key dimension) to get attention weights
    # exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True)) 
    # Subtract max for numerical stability
    # attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # A more numerically stable softmax implementation
    def softmax(x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    attention_weights = softmax(scores)
    
    # 5. Compute weighted sum of values: MatMul(Attention, V)
    output = np.matmul(attention_weights, V)
    
    return output, attention_weights
